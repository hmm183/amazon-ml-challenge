"""
Advanced Pairwise Feature Engineering Module.
Extracts 25+ fine-grained similarity signals between candidate pairs:
token sets, weighted edit distances, transliteration distances,
core brand exact matches, qualifier conflict penalties, unit number mismatches,
address component anchors, and group/rank-aware features.
"""
import re
from typing import List, Set, Tuple
import numpy as np
import polars as pl
from rapidfuzz import fuzz, distance

DIGIT_RE = re.compile(r"\b\d+\b")
UNIT_RE = re.compile(r"\b\d+[a-z]?\b", re.IGNORECASE)

COMMON_WORDS = {
    "group", "holdings", "trust", "enterprises", "services", "solutions",
    "associates", "industries", "international", "global", "national",
    "india", "bharat", "american", "usa", "us", "corp", "co", "ltd", "pvt", "llc", "inc", "private", "limited"
}

QUALIFIER_WORDS = {
    "motors", "tech", "technology", "technologies", "infra", "infrastructure",
    "agro", "agri", "foods", "hospitality", "pharma", "pharmaceuticals",
    "logistics", "retail", "chemicals", "textiles", "energy", "power",
    "finance", "capital", "ventures", "systems", "consulting", "software",
    "engineering", "metals", "minerals", "properties", "realty", "builders",
    "church", "school", "academy", "hospital", "clinic", "lab", "laboratories"
}

ORDINALS = {
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
    "1st", "2nd", "3rd", "4th", "5th", "one", "two", "three", "four"
}

def extract_digit_set(text: str) -> Set[str]:
    if not text:
        return set()
    return set(DIGIT_RE.findall(text))

def extract_units(addr: str) -> Set[str]:
    if not addr:
        return set()
    return set(UNIT_RE.findall(addr.lower()))

def extract_core_tokens(name: str) -> Set[str]:
    if not name:
        return set()
    return {w for w in re.findall(r"[a-z0-9]+", name.lower()) if w not in COMMON_WORDS}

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

FEATURE_COLUMNS = [
    "blocking_score",
    "name_wratio",
    "name_tset",
    "name_tsort",
    "name_jw",
    "tname_wr",
    "tname_tset",
    "addr_wratio",
    "addr_tset",
    "addr_jw",
    "brand_exact",
    "extra_qualifier",
    "dist_jacc",
    "exact_name",
    "first_tok",
    "unit_mismatch",
    "door_match",
    "post_match",
    "is_s2",
    "composite_sim",
    "s1_max_sim",
    "s1_mean_sim",
    "cand_rank",
    "margin_to_best",
    "is_top3"
]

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

    # Columns to select from S1 and S23
    s1_has_translit = "translit_name" in df_s1.columns
    s23_has_translit = "translit_name" in df_s23.columns
    s1_has_door = "door_plot" in df_s1.columns
    s23_has_door = "door_plot" in df_s23.columns

    s1_select = [
        pl.col("entity_id").alias("s1_id"),
        pl.col("clean_name").alias("s1_name"),
        pl.col("clean_addr").alias("s1_addr"),
        pl.col("postal_code").alias("s1_post")
    ]
    if s1_has_translit:
        s1_select.append(pl.col("translit_name").alias("s1_tname"))
    else:
        s1_select.append(pl.col("clean_name").alias("s1_tname"))

    if s1_has_door:
        s1_select.append(pl.col("door_plot").alias("s1_door"))
    else:
        s1_select.append(pl.lit("").alias("s1_door"))

    s23_select = [
        pl.col("entity_id").alias("s23_id"),
        pl.col("clean_name").alias("s23_name"),
        pl.col("clean_addr").alias("s23_addr"),
        pl.col("postal_code").alias("s23_post")
    ]
    if s23_has_translit:
        s23_select.append(pl.col("translit_name").alias("s23_tname"))
    else:
        s23_select.append(pl.col("clean_name").alias("s23_tname"))

    if s23_has_door:
        s23_select.append(pl.col("door_plot").alias("s23_door"))
    else:
        s23_select.append(pl.lit("").alias("s23_door"))

    merged = (
        cand_pairs_df
        .join(df_s1.select(s1_select), left_on="source1_entity_id", right_on="s1_id", how="inner")
        .join(df_s23.select(s23_select), left_on="candidate_entity_id", right_on="s23_id", how="inner")
    )

    n1_l = merged["s1_name"].to_list()
    n2_l = merged["s23_name"].to_list()
    a1_l = merged["s1_addr"].to_list()
    a2_l = merged["s23_addr"].to_list()
    tn1_l = merged["s1_tname"].to_list()
    tn2_l = merged["s23_tname"].to_list()
    p1_l = merged["s1_post"].to_list()
    p2_l = merged["s23_post"].to_list()
    d1_l = merged["s1_door"].to_list()
    d2_l = merged["s23_door"].to_list()
    cand_ids = merged["candidate_entity_id"].to_list()

    N = len(merged)
    name_wr = np.zeros(N, dtype=np.float32)
    name_tset = np.zeros(N, dtype=np.float32)
    name_tsort = np.zeros(N, dtype=np.float32)
    name_jw = np.zeros(N, dtype=np.float32)
    
    tname_wr = np.zeros(N, dtype=np.float32)
    tname_tset = np.zeros(N, dtype=np.float32)
    
    addr_wr = np.zeros(N, dtype=np.float32)
    addr_tset = np.zeros(N, dtype=np.float32)
    addr_jw = np.zeros(N, dtype=np.float32)
    
    brand_exact = np.zeros(N, dtype=np.float32)
    extra_qualifier = np.zeros(N, dtype=np.float32)
    dist_jacc = np.zeros(N, dtype=np.float32)
    exact_name = np.zeros(N, dtype=np.float32)
    first_tok = np.zeros(N, dtype=np.float32)
    unit_mismatch = np.zeros(N, dtype=np.float32)
    door_match = np.zeros(N, dtype=np.float32)
    post_match = np.zeros(N, dtype=np.float32)
    is_s2 = np.zeros(N, dtype=np.float32)

    for i in range(N):
        n1, n2 = n1_l[i], n2_l[i]
        a1, a2 = a1_l[i], a2_l[i]
        tn1, tn2 = tn1_l[i], tn2_l[i]
        d1, d2 = d1_l[i], d2_l[i]

        # Standard Name similarities
        name_wr[i] = fuzz.WRatio(n1, n2) / 100.0
        name_tset[i] = fuzz.token_set_ratio(n1, n2) / 100.0
        name_tsort[i] = fuzz.token_sort_ratio(n1, n2) / 100.0
        name_jw[i] = distance.JaroWinkler.similarity(n1, n2)

        # Transliterated Cross-Script similarities
        twr = fuzz.WRatio(tn1, tn2) / 100.0
        ttset = fuzz.token_set_ratio(tn1, tn2) / 100.0
        tname_wr[i] = max(name_wr[i], twr)
        tname_tset[i] = max(name_tset[i], ttset)

        # Address similarities
        addr_wr[i] = fuzz.WRatio(a1, a2) / 100.0
        addr_tset[i] = fuzz.token_set_ratio(a1, a2) / 100.0
        addr_jw[i] = distance.JaroWinkler.similarity(a1, a2)

        # Core Brand Exact and Discriminators
        core1 = extract_core_tokens(n1) or extract_core_tokens(tn1)
        core2 = extract_core_tokens(n2) or extract_core_tokens(tn2)
        if core1 and core2:
            if core1 == core2:
                brand_exact[i] = 1.0
            diff1 = core1 - core2
            diff2 = core2 - core1
            if (diff1 & QUALIFIER_WORDS) or (diff2 & QUALIFIER_WORDS):
                extra_qualifier[i] = -1.0
            elif (diff1 & ORDINALS) or (diff2 & ORDINALS):
                extra_qualifier[i] = -1.0
            inter = len(core1 & core2)
            union = len(core1 | core2)
            dist_jacc[i] = inter / union if union > 0 else 0.0

        exact_name[i] = 1.0 if (n1 and n1 == n2) or (tn1 and tn1 == tn2) else 0.0
        toks1, toks2 = n1.split(), n2.split()
        if toks1 and toks2 and toks1[0] == toks2[0]:
            first_tok[i] = 1.0
        elif tn1 and tn2 and tn1.split() and tn2.split() and tn1.split()[0] == tn2.split()[0]:
            first_tok[i] = 1.0

        # Unit Number Mismatch (detects different units in same complex)
        u1, u2 = extract_units(a1), extract_units(a2)
        if u1 and u2:
            if u1 == u2:
                unit_mismatch[i] = 1.0
            elif u1 & u2:
                unit_mismatch[i] = 0.5
            else:
                unit_mismatch[i] = -1.0

        # Door/plot match
        if d1 and d2 and d1 == d2:
            door_match[i] = 1.0

        # Postal match
        p1, p2 = p1_l[i], p2_l[i]
        if p1 and p2:
            post_match[i] = 1.0 if p1 == p2 else -1.0

        is_s2[i] = 1.0 if cand_ids[i].startswith("S2-") else 0.0

    df_out = merged.select([
        "source1_entity_id",
        "candidate_entity_id",
        "blocking_score"
    ]).with_columns([
        pl.Series("name_wratio", name_wr),
        pl.Series("name_tset", name_tset),
        pl.Series("name_tsort", name_tsort),
        pl.Series("name_jw", name_jw),
        pl.Series("tname_wr", tname_wr),
        pl.Series("tname_tset", tname_tset),
        pl.Series("addr_wratio", addr_wr),
        pl.Series("addr_tset", addr_tset),
        pl.Series("addr_jw", addr_jw),
        pl.Series("brand_exact", brand_exact),
        pl.Series("extra_qualifier", extra_qualifier),
        pl.Series("dist_jacc", dist_jacc),
        pl.Series("exact_name", exact_name),
        pl.Series("first_tok", first_tok),
        pl.Series("unit_mismatch", unit_mismatch),
        pl.Series("door_match", door_match),
        pl.Series("post_match", post_match),
        pl.Series("is_s2", is_s2),
        (0.50 * pl.Series(tname_wr) + 0.35 * pl.Series(addr_tset) + 0.15 * pl.Series(dist_jacc)).alias("composite_sim")
    ])

    # Group ranking features within S1 entity
    df_out = df_out.with_columns([
        pl.col("composite_sim").max().over("source1_entity_id").alias("s1_max_sim"),
        pl.col("composite_sim").mean().over("source1_entity_id").alias("s1_mean_sim"),
        pl.col("composite_sim").rank(descending=True).over("source1_entity_id").alias("cand_rank")
    ])
    df_out = df_out.with_columns([
        (pl.col("composite_sim") - pl.col("s1_max_sim")).alias("margin_to_best"),
        (pl.col("cand_rank") <= 3).cast(pl.Float32).alias("is_top3")
    ])
    return df_out
