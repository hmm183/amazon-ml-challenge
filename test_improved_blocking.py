"""
test_improved_blocking.py
Tests the upgraded 4-Pass Blocker on real data.
"""
import time
import re
import polars as pl
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn
from text_unidecode import unidecode
from unicodedata import normalize

LEGAL_SUFFIXES = (
    r"\b(pvt|ltd|limited|private|inc|incorporated|corp|corporation|llc|co|company|"
    r"enterprises?|services?|solutions?|associates?|group|holdings?|trust)\b"
)
NOISE_WORDS = r"\b(null|none|na|n/a)\b"

def clean_text_nfc(val: str) -> str:
    if not val: return ""
    return normalize("NFC", str(val).lower()).strip()

def safe_transliterate_collapsed(val: str) -> str:
    if not val: return ""
    try:
        res = unidecode(str(val)).lower().strip()
        # Collapse repeated letters from Indic mapping (dd -> d, tt -> t, etc.)
        res = re.sub(r"([a-z])\1+", r"\1", res)
        # Remove legal suffixes
        res = re.sub(LEGAL_SUFFIXES, " ", res)
        res = re.sub(r"\s+", " ", res).strip()
        return res
    except Exception:
        return str(val).lower().strip()

def extract_door_or_plot(addr: str) -> str:
    if not addr: return ""
    m = re.search(r"\b([a-z]?\d{1,4}[-/]?[a-z\d]{0,4})\b", addr.lower())
    if m:
        val = m.group(1).replace("-", "").replace("/", "")
        if len(val) >= 2 and any(c.isdigit() for c in val):
            return val
    return ""

def preprocess_df_improved(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns([
        pl.col("business_name").fill_null("").alias("raw_name"),
        pl.col("business_address").fill_null("").alias("raw_addr"),
        pl.col("country").fill_null("Unknown").alias("country")
    ])

    CLEAN_PUNCT = r"[^\w\s]"
    df = df.with_columns([
        pl.col("raw_name").map_elements(clean_text_nfc, return_dtype=pl.Utf8).str.replace_all(CLEAN_PUNCT, " ").str.replace_all(r"\s+", " ").str.strip_chars().alias("name_nopunct"),
        pl.col("raw_addr").map_elements(clean_text_nfc, return_dtype=pl.Utf8).str.replace_all(NOISE_WORDS, " ").str.replace_all(CLEAN_PUNCT, " ").str.replace_all(r"\s+", " ").str.strip_chars().alias("clean_addr")
    ])

    df = df.with_columns([
        pl.col("name_nopunct").str.replace_all(LEGAL_SUFFIXES, " ").str.replace_all(r"\s+", " ").str.strip_chars().alias("clean_name")
    ])

    df = df.with_columns([
        pl.col("raw_name").map_elements(safe_transliterate_collapsed, return_dtype=pl.Utf8).alias("translit_name"),
        pl.col("clean_addr").map_elements(safe_transliterate_collapsed, return_dtype=pl.Utf8).alias("translit_addr")
    ])

    # Country postal codes
    df = df.with_columns([
        pl.when(pl.col("country") == "US")
          .then(pl.col("clean_addr").str.extract(r"\b(\d{5}(?:-\d{4})?)\b", 1))
          .when(pl.col("country") == "India")
          .then(pl.col("clean_addr").str.extract(r"\b([1-9]\d{5})\b", 1))
          .when(pl.col("country") == "France")
          .then(pl.col("clean_addr").str.extract(r"\b(\d{5})\b", 1))
          .otherwise(pl.lit(None))
          .alias("postal_code")
    ])

    df = df.with_columns([
        pl.col("clean_addr").map_elements(extract_door_or_plot, return_dtype=pl.Utf8).alias("door_plot"),
        (pl.col("clean_name") + " " + pl.col("translit_name")).str.strip_chars().alias("name_combined"),
        (pl.col("clean_name") + " " + pl.col("translit_name") + " " + pl.col("clean_addr") + " " + pl.col("translit_addr")).alias("text_full")
    ])

    return df

print("[*] Loading real S1 sample (2000 entities)...")
s1_real = pl.read_csv("student_resource/dataset/train/train_source1.tsv", separator="\t", n_rows=2000)
s1_ids = set(s1_real["entity_id"])

gt_matches = (
    pl.scan_csv("student_resource/dataset/train/train_ground_truth.tsv", separator="\t")
    .filter(pl.col("source1_entity_id").is_in(s1_ids))
    .collect()
)

gt_pairs = set()
all_match_ids = set()
for r in gt_matches.iter_rows(named=True):
    s1_id = r["source1_entity_id"]
    raw = r["matched_entity_ids"]
    if raw and str(raw).strip() and str(raw) != "null":
        for x in str(raw).split(","):
            if x.strip():
                gt_pairs.add((s1_id, x.strip()))
                all_match_ids.add(x.strip())

total_true_links = len(gt_pairs)
print(f"Total True Links: {total_true_links}")

target_s2 = {x for x in all_match_ids if x.startswith("S2-")}
target_s3 = {x for x in all_match_ids if x.startswith("S3-")}

s2_targets = pl.scan_csv("student_resource/dataset/train/train_source2.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s2)).collect()
s3_targets = pl.scan_csv("student_resource/dataset/train/train_source3.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s3)).collect()
s2_bg = pl.read_csv("student_resource/dataset/train/train_source2.tsv", separator="\t", n_rows=250000)
s3_bg = pl.read_csv("student_resource/dataset/train/train_source3.tsv", separator="\t", n_rows=250000)

df_s2 = pl.concat([s2_targets, s2_bg]).unique(subset=["entity_id"])
df_s3 = pl.concat([s3_targets, s3_bg]).unique(subset=["entity_id"])

print(f"Pre-processing {len(s1_real)} S1 and {len(df_s2) + len(df_s3):,} S2/S3 candidates...")
t0 = time.time()
p_s1 = preprocess_df_improved(s1_real)
p_s2 = preprocess_df_improved(df_s2)
p_s3 = preprocess_df_improved(df_s3)
print(f"Pre-processing done in {time.time()-t0:.2f}s")

def block_improved(df_s1, df_s23, top_k=30):
    s1_ids = df_s1["entity_id"].to_numpy()
    s23_ids = df_s23["entity_id"].to_numpy()

    # Pass 1: Full text
    vec_full = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=2, max_df=0.45, sublinear_tf=True)
    X_s23_full = vec_full.fit_transform(df_s23["text_full"].to_list())
    X_s1_full = vec_full.transform(df_s1["text_full"].to_list())
    sim_full = sp_matmul_topn(X_s1_full, X_s23_full.T.tocsr(), top_n=top_k, threshold=0.08)
    cx_full = sim_full.tocoo()

    pairs_dict = {}
    for r, c, d in zip(cx_full.row, cx_full.col, cx_full.data):
        pairs_dict[(r, c)] = float(d)

    # Pass 2: Name combined (clean_name + translit_name) with char (2, 3)-grams
    vec_name = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), min_df=2, max_df=0.45, sublinear_tf=True)
    X_s23_name = vec_name.fit_transform(df_s23["name_combined"].to_list())
    X_s1_name = vec_name.transform(df_s1["name_combined"].to_list())
    sim_name = sp_matmul_topn(X_s1_name, X_s23_name.T.tocsr(), top_n=20, threshold=0.10)
    cx_name = sim_name.tocoo()
    for r, c, d in zip(cx_name.row, cx_name.col, cx_name.data):
        key = (r, c)
        score = float(d) * 0.90
        if key not in pairs_dict or score > pairs_dict[key]:
            pairs_dict[key] = score


    # Pass 3: Address
    vec_addr = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=2, max_df=0.45, sublinear_tf=True)
    X_s23_addr = vec_addr.fit_transform(df_s23["clean_addr"].to_list())
    X_s1_addr = vec_addr.transform(df_s1["clean_addr"].to_list())
    sim_addr = sp_matmul_topn(X_s1_addr, X_s23_addr.T.tocsr(), top_n=15, threshold=0.18)
    cx_addr = sim_addr.tocoo()
    for r, c, d in zip(cx_addr.row, cx_addr.col, cx_addr.data):
        key = (r, c)
        score = float(d) * 0.85
        if key not in pairs_dict or score > pairs_dict[key]:
            pairs_dict[key] = score

    rows = [s1_ids[r] for (r, c) in pairs_dict.keys()]
    cols = [s23_ids[c] for (r, c) in pairs_dict.keys()]
    scores = list(pairs_dict.values())

    cand_df = pl.DataFrame({
        "source1_entity_id": pl.Series(rows, dtype=pl.Utf8),
        "candidate_entity_id": pl.Series(cols, dtype=pl.Utf8),
        "blocking_score": pl.Series(scores, dtype=pl.Float32)
    })
    return cand_df.sort(["source1_entity_id", "blocking_score"], descending=[False, True]).group_by("source1_entity_id").head(top_k)

print("[*] Running Upgraded Blocker...")
t0 = time.time()
cands = []
for c in p_s1["country"].unique().to_list():
    if c is None: continue
    s1_c = p_s1.filter(pl.col("country") == c)
    s2_c = p_s2.filter(pl.col("country") == c)
    s3_c = p_s3.filter(pl.col("country") == c)
    cands.append(block_improved(s1_c, s2_c, top_k=40))
    cands.append(block_improved(s1_c, s3_c, top_k=40))


cand_all = pl.concat(cands).unique(subset=["source1_entity_id", "candidate_entity_id"])
print(f"Blocking complete in {time.time()-t0:.2f}s! Generated {len(cand_all):,} candidate pairs.")

found_pairs = {(r["source1_entity_id"], r["candidate_entity_id"]) for r in cand_all.iter_rows(named=True)}
captured = len(gt_pairs & found_pairs)
missed = len(gt_pairs - found_pairs)
recall = captured / total_true_links * 100

print(f"\n" + "="*50)
print(f"PREVIOUS BLOCKING RECALL: 98.85% (118 missed)")
print(f"UPGRADED BLOCKING RECALL: {recall:.2f}% ({captured}/{total_true_links} captured, {missed} missed)")
print("="*50)

p_s23 = pl.concat([p_s2, p_s3], how="vertical_relaxed")
s1_lookup = {r["entity_id"]: r for r in p_s1.iter_rows(named=True)}
s23_lookup = {r["entity_id"]: r for r in p_s23.iter_rows(named=True)}

def safe_s(v):
    if v is None: return ""
    return str(v).encode("ascii", errors="replace").decode("ascii")

rem_missed = gt_pairs - found_pairs
print(f"\nRemaining Missed: {len(rem_missed)}")
for s1, c in list(rem_missed)[:8]:
    r1 = s1_lookup.get(s1, {})
    r2 = s23_lookup.get(c, {})
    print("-" * 50)
    print(f"S1 ({s1}) [{safe_s(r1.get('country'))}]:")
    print(f"  Name: {safe_s(r1.get('clean_name'))} | Translit: {safe_s(r1.get('translit_name'))}")
    print(f"  Addr: {safe_s(r1.get('clean_addr'))}")
    print(f"  Post: {safe_s(r1.get('postal_code'))} | Door: {safe_s(r1.get('door_plot'))}")
    print(f"Cand ({c}) [{safe_s(r2.get('country'))}]:")
    print(f"  Name: {safe_s(r2.get('clean_name'))} | Translit: {safe_s(r2.get('translit_name'))}")
    print(f"  Addr: {safe_s(r2.get('clean_addr'))}")
    print(f"  Post: {safe_s(r2.get('postal_code'))} | Door: {safe_s(r2.get('door_plot'))}")

