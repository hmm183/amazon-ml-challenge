"""
Advanced Pairwise Feature Engineering Module.
Extracts 20+ fine-grained similarity signals between candidate pairs:
token sets, weighted edit distances, numeric digit overlaps, substring containment,
address component anchors, and composite semantic scores.
"""
import re
from typing import List, Set, Tuple
import numpy as np
import polars as pl
from rapidfuzz import fuzz

DIGIT_RE = re.compile(r"\b\d+\b")

def extract_digit_set(text: str) -> Set[str]:
    if not text:
        return set()
    return set(DIGIT_RE.findall(text))

def jaccard_set(s1: Set[str], s2: Set[str]) -> float:
    if not s1 or not s2:
        return 0.0
    intersection = len(s1 & s2)
    union = len(s1 | s2)
    return intersection / union if union > 0 else 0.0

def common_prefix_len(s1: str, s2: str) -> int:
    idx = 0
    min_len = min(len(s1), len(s2))
    while idx < min_len and s1[idx] == s2[idx]:
        idx += 1
    return idx

def compute_pairwise_features(
    cand_pairs_df: pl.DataFrame,
    df_s1: pl.DataFrame,
    df_s23: pl.DataFrame
) -> pl.DataFrame:
    """
    Performs zero-copy parallel joins between candidate pairs and source text,
    then computes vector-level similarity features.
    """
    if len(cand_pairs_df) == 0:
        return pl.DataFrame()

    # 1. Join candidate pairs with S1 and S23
    s1_cols = df_s1.select([
        pl.col("entity_id").alias("s1_id"),
        pl.col("clean_name").alias("s1_name"),
        pl.col("clean_addr").alias("s1_addr"),
        pl.col("first_token").alias("s1_first"),
        pl.col("postal_code").alias("s1_post")
    ])

    s23_cols = df_s23.select([
        pl.col("entity_id").alias("s23_id"),
        pl.col("clean_name").alias("s23_name"),
        pl.col("clean_addr").alias("s23_addr"),
        pl.col("first_token").alias("s23_first"),
        pl.col("postal_code").alias("s23_post")
    ])

    merged = (
        cand_pairs_df
        .join(s1_cols, left_on="source1_entity_id", right_on="s1_id", how="inner")
        .join(s23_cols, left_on="candidate_entity_id", right_on="s23_id", how="inner")
    )

    n1_list = merged["s1_name"].to_list()
    n2_list = merged["s23_name"].to_list()
    a1_list = merged["s1_addr"].to_list()
    a2_list = merged["s23_addr"].to_list()

    f1_list = merged["s1_first"].to_list()
    f2_list = merged["s23_first"].to_list()
    p1_list = merged["s1_post"].to_list()
    p2_list = merged["s23_post"].to_list()
    cand_ids = merged["candidate_entity_id"].to_list()

    N = len(merged)
    name_wratio = np.zeros(N, dtype=np.float32)
    name_token_sort = np.zeros(N, dtype=np.float32)
    name_token_set = np.zeros(N, dtype=np.float32)
    addr_wratio = np.zeros(N, dtype=np.float32)
    addr_token_set = np.zeros(N, dtype=np.float32)
    name_jaccard = np.zeros(N, dtype=np.float32)
    addr_jaccard = np.zeros(N, dtype=np.float32)
    digit_overlap = np.zeros(N, dtype=np.float32)
    exact_name = np.zeros(N, dtype=np.float32)
    first_token_match = np.zeros(N, dtype=np.float32)
    postal_match = np.zeros(N, dtype=np.float32)
    name_len_diff = np.zeros(N, dtype=np.float32)

    # New discriminative features
    name_substring = np.zeros(N, dtype=np.float32)
    common_tokens = np.zeros(N, dtype=np.float32)
    prefix_ratio = np.zeros(N, dtype=np.float32)
    addr_first_match = np.zeros(N, dtype=np.float32)
    composite_sim = np.zeros(N, dtype=np.float32)
    is_source2 = np.zeros(N, dtype=np.float32)

    for i in range(N):
        n1, n2 = n1_list[i], n2_list[i]
        a1, a2 = a1_list[i], a2_list[i]

        # Name string distances
        wr = fuzz.WRatio(n1, n2) / 100.0
        ts = fuzz.token_sort_ratio(n1, n2) / 100.0
        tset = fuzz.token_set_ratio(n1, n2) / 100.0
        name_wratio[i] = wr
        name_token_sort[i] = ts
        name_token_set[i] = tset

        # Address string distances
        awr = fuzz.WRatio(a1, a2) / 100.0
        atset = fuzz.token_set_ratio(a1, a2) / 100.0
        addr_wratio[i] = awr
        addr_token_set[i] = atset

        # Token set jaccard
        tokens1, tokens2 = set(n1.split()), set(n2.split())
        inter_tokens = len(tokens1 & tokens2)
        name_jaccard[i] = inter_tokens / len(tokens1 | tokens2) if (tokens1 or tokens2) else 0.0
        common_tokens[i] = float(inter_tokens)

        addr_t1, addr_t2 = set(a1.split()), set(a2.split())
        addr_jaccard[i] = jaccard_set(addr_t1, addr_t2)

        # Numbers / digits overlap
        d1, d2 = extract_digit_set(a1), extract_digit_set(a2)
        digit_overlap[i] = jaccard_set(d1, d2)

        # Exact name & first token
        exact_name[i] = 1.0 if (n1 == n2 and len(n1) > 0) else 0.0
        first_token_match[i] = 1.0 if (f1_list[i] and f1_list[i] == f2_list[i]) else 0.0

        # Substring containment
        if n1 and n2 and (n1 in n2 or n2 in n1):
            name_substring[i] = 1.0

        # Prefix ratio
        if n1 and n2:
            min_l = min(len(n1), len(n2))
            prefix_ratio[i] = common_prefix_len(n1, n2) / min_l if min_l > 0 else 0.0

        # Address first word match (often street number or main word)
        a1_first = a1.split()[0] if a1 else ""
        a2_first = a2.split()[0] if a2 else ""
        addr_first_match[i] = 1.0 if (a1_first and a1_first == a2_first) else 0.0

        # Composite score
        composite_sim[i] = 0.55 * ts + 0.45 * atset

        # Source indicator
        is_source2[i] = 1.0 if cand_ids[i].startswith("S2-") else 0.0

        # Postal match flag
        post1, post2 = p1_list[i], p2_list[i]
        if post1 and post2:
            postal_match[i] = 1.0 if post1 == post2 else -1.0
        else:
            postal_match[i] = 0.0

        # Length difference
        max_l = max(len(n1), len(n2))
        name_len_diff[i] = abs(len(n1) - len(n2)) / max_l if max_l > 0 else 0.0

    feature_df = merged.select([
        "source1_entity_id",
        "candidate_entity_id",
        "blocking_score"
    ]).with_columns([
        pl.Series("name_wratio", name_wratio),
        pl.Series("name_token_sort", name_token_sort),
        pl.Series("name_token_set", name_token_set),
        pl.Series("addr_wratio", addr_wratio),
        pl.Series("addr_token_set", addr_token_set),
        pl.Series("name_jaccard", name_jaccard),
        pl.Series("addr_jaccard", addr_jaccard),
        pl.Series("digit_overlap", digit_overlap),
        pl.Series("exact_name", exact_name),
        pl.Series("first_token_match", first_token_match),
        pl.Series("postal_match", postal_match),
        pl.Series("name_len_diff", name_len_diff),
        pl.Series("name_substring", name_substring),
        pl.Series("common_tokens", common_tokens),
        pl.Series("prefix_ratio", prefix_ratio),
        pl.Series("addr_first_match", addr_first_match),
        pl.Series("composite_sim", composite_sim),
        pl.Series("is_source2", is_source2)
    ])

    return feature_df
