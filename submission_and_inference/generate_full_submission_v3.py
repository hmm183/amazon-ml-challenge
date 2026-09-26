"""
generate_full_submission_v3.py
==============================
Production submission — LightGBM only (no XLM-RoBERTa to save time).
Single-pass char 3-gram TF-IDF blocking with pre-fitted vectorizer.
"""
import sys
import os
import time
import gc
from pathlib import Path

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in [
    PROJECT_ROOT / "code" / "business_entity_resolution",
    PROJECT_ROOT / "evaluation_and_audits",
    PROJECT_ROOT / "approaches" / "01_blocking_and_features",
    PROJECT_ROOT / "approaches" / "02_lightgbm_pipeline",
]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
REPO_SRC = PROJECT_ROOT / "code" / "business_entity_resolution"

import polars as pl
import numpy as np
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn
from src.preprocess import preprocess_dataframe
from src.features import compute_pairwise_features, FEATURE_COLUMNS
from src.train import apply_decision_boundary

OUT_DIR = Path("output")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_MATCHING = OUT_DIR / "matching_results.tsv"
OUT_CANDIDATES = OUT_DIR / "candidate_pairs.tsv"

TEST_DIR = Path("student_resource/dataset/test")
TEST_S1 = TEST_DIR / "test_source1.tsv"
TEST_S2 = TEST_DIR / "test_source2.tsv"
TEST_S3 = TEST_DIR / "test_source3.tsv"

CHUNK_SIZE = 25000

print("=" * 75, flush=True)
print("[*] Full Submission Generator v3 — LightGBM + Pre-fitted Char 3-gram", flush=True)
print(f"[*] Output: {OUT_MATCHING} & {OUT_CANDIDATES}", flush=True)
print("=" * 75, flush=True)

# =============================================================================
# 1. Train LightGBM
# =============================================================================
print("\n[Step 1/4] Training LightGBM...", flush=True)
t0 = time.perf_counter()

train_feat_df = pl.read_parquet("cache_feat_train_50k.parquet")
X_tr = train_feat_df.select(FEATURE_COLUMNS).to_numpy()
y_tr = train_feat_df["label"].to_numpy().astype(np.float32)

lgb_model = lgb.LGBMClassifier(
    objective="binary", metric="binary_logloss",
    learning_rate=0.03, num_leaves=255, max_depth=15,
    min_child_samples=25, subsample=0.85, colsample_bytree=0.85,
    n_estimators=600, random_state=42, verbose=-1, n_jobs=-1
)
lgb_model.fit(X_tr, y_tr)
del train_feat_df, X_tr, y_tr
gc.collect()
print(f"[+] LightGBM trained in {time.perf_counter() - t0:.2f}s", flush=True)

# =============================================================================
# 2. Initialize Output Files
# =============================================================================
print("\n[Step 2/4] Initializing output TSV files...", flush=True)
with open(OUT_MATCHING, "w", encoding="utf-8") as f_m, open(OUT_CANDIDATES, "w", encoding="utf-8") as f_c:
    f_m.write("source1_entity_id\tmatched_entity_ids\n")
    f_c.write("source1_entity_id\tcandidate_entity_ids\n")

# =============================================================================
# 3. Country-by-Country Inference
# =============================================================================
print("\n[Step 3/4] Running Country-by-Country Inference...", flush=True)
total_start = time.perf_counter()
total_entities = 0

countries = ["France", "US", "India"]

for country in countries:
    c_start = time.perf_counter()
    print(f"\n{'='*60}", flush=True)
    print(f"[*] Processing Country: {country}", flush=True)
    print(f"{'='*60}", flush=True)

    # Load raw records
    t_load = time.perf_counter()
    s1_raw = pl.scan_csv(str(TEST_S1), separator="\t").filter(pl.col("country") == country).collect()
    s2_raw = pl.scan_csv(str(TEST_S2), separator="\t").filter(pl.col("country") == country).collect()
    s3_raw = pl.scan_csv(str(TEST_S3), separator="\t").filter(pl.col("country") == country).collect()
    n_s1 = len(s1_raw)
    print(f"[+] Loaded {country}: S1={n_s1:,}, S2={len(s2_raw):,}, S3={len(s3_raw):,} in {time.perf_counter() - t_load:.2f}s", flush=True)

    # Preprocess S2 and S3 ONCE
    t_prep = time.perf_counter()
    p_s2 = preprocess_dataframe(s2_raw)
    p_s3 = preprocess_dataframe(s3_raw)
    p_s23 = pl.concat([p_s2, p_s3], how="vertical_relaxed")
    print(f"[+] Preprocessed S2+S3 ({len(p_s23):,} rows) in {time.perf_counter() - t_prep:.2f}s", flush=True)

    del s2_raw, s3_raw
    gc.collect()

    # Pre-fit char 3-gram TF-IDF on S2+S3 text_full ONCE
    t_vec = time.perf_counter()
    vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 3),
        min_df=5, max_df=0.20, sublinear_tf=True
    )
    # Fit on S2+S3 corpus
    corpus_s23 = p_s23["text_full"].to_list()
    vec.fit(corpus_s23)
    del corpus_s23
    gc.collect()

    # Pre-project S2 and S3 matrices
    X_s2 = vec.transform(p_s2["text_full"].to_list()).tocsr()
    X_s3 = vec.transform(p_s3["text_full"].to_list()).tocsr()
    X_s2_T = X_s2.T.tocsr()
    X_s3_T = X_s3.T.tocsr()

    s2_ids = p_s2["entity_id"].to_numpy()
    s3_ids = p_s3["entity_id"].to_numpy()
    print(f"[+] Pre-fitted vectorizer and projected S2+S3 in {time.perf_counter() - t_vec:.2f}s (vocab={len(vec.vocabulary_):,})", flush=True)

    # Process S1 in chunks
    n_chunks = (n_s1 + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"[*] Processing {n_s1:,} S1 entities across {n_chunks} chunks of ~{CHUNK_SIZE:,}...", flush=True)

    for chunk_idx in range(n_chunks):
        ch_start = time.perf_counter()
        start_row = chunk_idx * CHUNK_SIZE
        end_row = min(start_row + CHUNK_SIZE, n_s1)
        s1_chunk_raw = s1_raw.slice(start_row, end_row - start_row)
        chunk_s1_ids = s1_chunk_raw["entity_id"].to_list()

        # Preprocess S1 chunk
        p_s1_chunk = preprocess_dataframe(s1_chunk_raw)
        s1_ids_np = p_s1_chunk["entity_id"].to_numpy()

        # ---- BLOCKING: transform S1 + sp_matmul_topn ----
        X_s1 = vec.transform(p_s1_chunk["text_full"].to_list())

        sim_s2 = sp_matmul_topn(X_s1, X_s2_T, top_n=20, threshold=0.14, n_threads=16).tocoo()
        sim_s3 = sp_matmul_topn(X_s1, X_s3_T, top_n=20, threshold=0.14, n_threads=16).tocoo()

        cands_s2 = pl.DataFrame({
            "source1_entity_id": s1_ids_np[sim_s2.row],
            "candidate_entity_id": s2_ids[sim_s2.col],
            "blocking_score": sim_s2.data.astype(np.float32)
        }).sort(["source1_entity_id", "blocking_score"], descending=[False, True]).group_by("source1_entity_id").head(20)

        cands_s3 = pl.DataFrame({
            "source1_entity_id": s1_ids_np[sim_s3.row],
            "candidate_entity_id": s3_ids[sim_s3.col],
            "blocking_score": sim_s3.data.astype(np.float32)
        }).sort(["source1_entity_id", "blocking_score"], descending=[False, True]).group_by("source1_entity_id").head(20)

        cands_chunk = pl.concat([cands_s2, cands_s3], how="vertical")
        t_block = time.perf_counter() - ch_start

        # ---- FEATURES ----
        t_feat = time.perf_counter()
        feats_chunk = compute_pairwise_features(cands_chunk, p_s1_chunk, p_s23)
        t_feat_elapsed = time.perf_counter() - t_feat

        # ---- LIGHTGBM PREDICT ----
        if len(feats_chunk) > 0:
            X_chunk = feats_chunk.select(FEATURE_COLUMNS).to_numpy()
            probs = lgb_model.predict_proba(X_chunk)[:, 1]

            preds_chunk = apply_decision_boundary(
                feats_chunk, probs,
                base_t=0.45, margin_d=-0.25, s_gate=0.64,
                all_s1_ids=set(chunk_s1_ids)
            )
        else:
            preds_chunk = {s1: set() for s1 in chunk_s1_ids}

        # ---- BUILD CANDIDATE MAP ----
        cands_by_ent = {}
        for r in cands_chunk.iter_rows(named=True):
            cands_by_ent.setdefault(r["source1_entity_id"], []).append(r["candidate_entity_id"])

        # ---- STREAM TO DISK ----
        with open(OUT_MATCHING, "a", encoding="utf-8") as f_m, open(OUT_CANDIDATES, "a", encoding="utf-8") as f_c:
            for s1_id in chunk_s1_ids:
                c_list = cands_by_ent.get(s1_id, [])
                f_c.write(f"{s1_id}\t{','.join(c_list)}\n")
                m_list = sorted(list(preds_chunk.get(s1_id, set())))
                f_m.write(f"{s1_id}\t{','.join(m_list)}\n")

        total_entities += len(chunk_s1_ids)
        elapsed_ch = time.perf_counter() - ch_start
        print(f"  [{country}] Chunk {chunk_idx+1:2d}/{n_chunks} | {len(chunk_s1_ids):,} ent | {len(cands_chunk):,} cands | Block:{t_block:.1f}s Feat:{t_feat_elapsed:.1f}s Total:{elapsed_ch:.1f}s | Done: {total_entities:,}/{1732544:,} ({total_entities/1732544*100:.1f}%)", flush=True)

        del s1_chunk_raw, p_s1_chunk, cands_s2, cands_s3, cands_chunk, feats_chunk, preds_chunk, cands_by_ent
        gc.collect()

    print(f"[+] Completed {country} ({n_s1:,} entities) in {(time.perf_counter() - c_start)/60:.2f} mins.", flush=True)

    del s1_raw, p_s2, p_s3, p_s23, X_s2, X_s3, X_s2_T, X_s3_T
    gc.collect()

print(f"\n{'='*75}", flush=True)
print(f"[+] Full 1.73M Test Inference Finished in {(time.perf_counter() - total_start)/60:.2f} mins!", flush=True)
print(f"{'='*75}", flush=True)

# =============================================================================
# 4. Validate
# =============================================================================
print("\n[Step 4/4] Validating...", flush=True)

with open(OUT_MATCHING, "r", encoding="utf-8") as f:
    match_rows = sum(1 for _ in f) - 1
with open(OUT_CANDIDATES, "r", encoding="utf-8") as f:
    cand_rows = sum(1 for _ in f) - 1

print(f"[*] matching_results.tsv rows: {match_rows:,} (Expected: 1,732,544)", flush=True)
print(f"[*] candidate_pairs.tsv  rows: {cand_rows:,} (Expected: 1,732,544)", flush=True)

assert match_rows == 1732544, f"Mismatch: {match_rows} != 1732544"
assert cand_rows == 1732544, f"Mismatch: {cand_rows} != 1732544"
print("[+] Row counts match!", flush=True)

import subprocess
val_cmd = f"python student_resource/utils/validate_submission.py --matching {OUT_MATCHING} --candidate {OUT_CANDIDATES} --test-dir {TEST_DIR} --check-ids"
print(f"[*] Running: {val_cmd}", flush=True)
res = subprocess.run(val_cmd, shell=True, capture_output=True, text=True)
print(res.stdout, flush=True)
if res.stderr:
    print(res.stderr, flush=True)

if res.returncode == 0:
    print("\n" + "="*75, flush=True)
    print("SUCCESS! Submission files generated and validated.", flush=True)
    print("="*75, flush=True)
else:
    print("WARNING: Validator reported issues.", flush=True)
