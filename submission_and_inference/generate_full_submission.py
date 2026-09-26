"""
generate_full_submission.py
===========================
Generates the official competition submission files:
- output/matching_results.tsv (Full matches for all 1,732,544 test entities)
- output/candidate_pairs.tsv  (Candidate pairs for all 1,732,544 test entities)

Processes S1 in country chunks with direct streaming disk writes to guarantee
predictable memory usage (< 4 GB RAM) and steady real-time progress.
Runs official validation at completion.
"""
import sys
import os
import time
import gc
from pathlib import Path

# Force UTF-8 stdout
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
from src.preprocess import preprocess_dataframe
from src.blocking import block_country_partition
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

CHUNK_SIZE = 25000  # 25k entities per chunk for fast, steady throughput

print("=" * 75)
print("[*] Generating Full Competition Submission Files (1,732,544 Test Records)")
print(f"[*] Destination: {OUT_MATCHING} & {OUT_CANDIDATES}")
print("=" * 75)

# -----------------------------------------------------------------------------
# 1. Train / Load Winning LightGBM Model
# -----------------------------------------------------------------------------
print("\n[Step 1/4] Training 255-leaf LightGBM Model on 2.4M Training Pairs...")
t0 = time.perf_counter()

train_feat_df = pl.read_parquet("cache_feat_train_50k.parquet")
X_tr = train_feat_df.select(FEATURE_COLUMNS).to_numpy()
y_tr = train_feat_df["label"].to_numpy().astype(np.float32)

lgb_model = lgb.LGBMClassifier(
    objective="binary",
    metric="binary_logloss",
    learning_rate=0.03,
    num_leaves=255,
    max_depth=15,
    min_child_samples=25,
    subsample=0.85,
    colsample_bytree=0.85,
    n_estimators=600,
    random_state=42,
    verbose=-1,
    n_jobs=-1
)
lgb_model.fit(X_tr, y_tr)
print(f"[+] LightGBM Model trained in {time.perf_counter() - t0:.2f}s")

# Free training features from memory
del train_feat_df, X_tr, y_tr
gc.collect()

# -----------------------------------------------------------------------------
# 2. Initialize Output TSV Files with Headers
# -----------------------------------------------------------------------------
print("\n[Step 2/4] Initializing output TSV files with official competition headers...")
with open(OUT_MATCHING, "w", encoding="utf-8") as f_m, open(OUT_CANDIDATES, "w", encoding="utf-8") as f_c:
    f_m.write("source1_entity_id\tmatched_entity_ids\n")
    f_c.write("source1_entity_id\tcandidate_entity_ids\n")

print(f"[+] Clean output files initialized at {OUT_MATCHING} and {OUT_CANDIDATES}")

# -----------------------------------------------------------------------------
# 3. Country-by-Country Chunked Inference & Direct Streaming
# -----------------------------------------------------------------------------
print("\n[Step 3/4] Running Country-by-Country Inference on 1.73M Test Records...")
total_start = time.perf_counter()
total_entities_processed = 0

countries = ["France", "US", "India"]

for country in countries:
    c_start = time.perf_counter()
    print(f"\n{'='*60}")
    print(f"[*] Processing Country: {country}")
    print(f"{'='*60}")
    
    # Fast load country records using Polars
    t_load = time.perf_counter()
    s1_country = pl.scan_csv(str(TEST_S1), separator="\t").filter(pl.col("country") == country).collect()
    s2_country = pl.scan_csv(str(TEST_S2), separator="\t").filter(pl.col("country") == country).collect()
    s3_country = pl.scan_csv(str(TEST_S3), separator="\t").filter(pl.col("country") == country).collect()
    
    n_s1 = len(s1_country)
    print(f"[+] Loaded raw {country} records in {time.perf_counter() - t_load:.2f}s: S1={n_s1:,}, S2={len(s2_country):,}, S3={len(s3_country):,}")
    
    # Preprocess S2 and S3 once for this country
    t_prep = time.perf_counter()
    p_s2 = preprocess_dataframe(s2_country)
    p_s3 = preprocess_dataframe(s3_country)
    p_s23 = pl.concat([p_s2, p_s3], how="vertical_relaxed")
    print(f"[+] Preprocessed candidate pools (S2 + S3 = {len(p_s23):,} rows) in {time.perf_counter() - t_prep:.2f}s")
    
    del s2_country, s3_country
    gc.collect()
    
    # Process S1 in chunks of CHUNK_SIZE
    n_chunks = (n_s1 + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"[*] Processing {n_s1:,} S1 entities across {n_chunks} chunks of ~{CHUNK_SIZE:,}...")
    
    for chunk_idx in range(n_chunks):
        ch_start = time.perf_counter()
        start_row = chunk_idx * CHUNK_SIZE
        end_row = min(start_row + CHUNK_SIZE, n_s1)
        s1_chunk_raw = s1_country.slice(start_row, end_row - start_row)
        chunk_s1_ids = s1_chunk_raw["entity_id"].to_list()
        
        # Preprocess S1 chunk
        p_s1_chunk = preprocess_dataframe(s1_chunk_raw)
        
        # Candidate blocking (top 20 S2 + top 20 S3)
        cands_s2 = block_country_partition(p_s1_chunk, p_s2, top_k=20)
        cands_s3 = block_country_partition(p_s1_chunk, p_s3, top_k=20)
        cands_chunk = pl.concat([cands_s2, cands_s3], how="vertical")
        
        # Extract features
        feats_chunk = compute_pairwise_features(cands_chunk, p_s1_chunk, p_s23)
        
        # Predict probabilities
        if len(feats_chunk) > 0:
            X_chunk = feats_chunk.select(FEATURE_COLUMNS).to_numpy()
            probs_chunk = lgb_model.predict_proba(X_chunk)[:, 1]
            
            # Apply calibrated 3-stage decision engine (tau=0.45, delta=-0.25, gate=0.64)
            preds_chunk = apply_decision_boundary(
                feats_chunk,
                probs_chunk,
                base_t=0.45,
                margin_d=-0.25,
                s_gate=0.64,
                all_s1_ids=set(chunk_s1_ids)
            )
        else:
            preds_chunk = {s1: set() for s1 in chunk_s1_ids}
            
        # Map candidates by entity
        cands_by_ent = {}
        for r in cands_chunk.iter_rows(named=True):
            cands_by_ent.setdefault(r["source1_entity_id"], []).append(r["candidate_entity_id"])
            
        # Stream results to disk
        with open(OUT_MATCHING, "a", encoding="utf-8") as f_m, open(OUT_CANDIDATES, "a", encoding="utf-8") as f_c:
            for s1_id in chunk_s1_ids:
                # Candidate list
                c_list = cands_by_ent.get(s1_id, [])
                f_c.write(f"{s1_id}\t{','.join(c_list)}\n")
                
                # Matched list
                m_list = sorted(list(preds_chunk.get(s1_id, set())))
                f_m.write(f"{s1_id}\t{','.join(m_list)}\n")
                
        total_entities_processed += len(chunk_s1_ids)
        elapsed_ch = time.perf_counter() - ch_start
        print(f"  [{country}] Chunk {chunk_idx + 1:2d}/{n_chunks} ({len(chunk_s1_ids):,} entities) done in {elapsed_ch:.1f}s | Total Done: {total_entities_processed:,}/{1732544:,} ({total_entities_processed/1732544*100:.1f}%)")
        
        # Free chunk memory
        del s1_chunk_raw, p_s1_chunk, cands_s2, cands_s3, cands_chunk, feats_chunk, preds_chunk, cands_by_ent
        gc.collect()

    print(f"[+] Completed {country} ({n_s1:,} entities) in {(time.perf_counter() - c_start)/60:.2f} mins.")
    del s1_country, p_s2, p_s3, p_s23
    gc.collect()

print(f"\n{'='*75}")
print(f"[+] Full 1.73M Test Inference Finished in {(time.perf_counter() - total_start)/60:.2f} mins!")
print(f"{'='*75}")

# -----------------------------------------------------------------------------
# 4. Verify Output Row Counts & Run Official Validator
# -----------------------------------------------------------------------------
print("\n[Step 4/4] Validating Generated Submission Files...")

with open(OUT_MATCHING, "r", encoding="utf-8") as f:
    match_rows = sum(1 for _ in f) - 1  # minus header

with open(OUT_CANDIDATES, "r", encoding="utf-8") as f:
    cand_rows = sum(1 for _ in f) - 1

print(f"[*] matching_results.tsv rows: {match_rows:,} (Expected: 1,732,544)")
print(f"[*] candidate_pairs.tsv  rows: {cand_rows:,} (Expected: 1,732,544)")

assert match_rows == 1732544, f"Mismatch in matching rows: {match_rows} != 1732544"
assert cand_rows == 1732544, f"Mismatch in candidate rows: {cand_rows} != 1732544"

print("[+] Row counts exactly match 1,732,544!")

# Run official validator
print("\n[*] Executing official validate_submission.py against full test set...")
val_script = Path("student_resource/utils/validate_submission.py")
val_cmd = f"python {val_script} --matching {OUT_MATCHING} --candidate {OUT_CANDIDATES} --test-dir {TEST_DIR} --check-ids"
print(f"[*] Running: {val_cmd}")

import subprocess
res = subprocess.run(val_cmd, shell=True, capture_output=True, text=True)
print("\n--- Official Validator Output ---")
print(res.stdout)
if res.stderr:
    print(res.stderr)

if res.returncode == 0:
    print("\n" + "="*75)
    print("SUCCESS! Official Submission Files Generated and Verified 100% PASS.")
    print(f"  1. matching_results.tsv: {OUT_MATCHING}")
    print(f"  2. candidate_pairs.tsv:  {OUT_CANDIDATES}")
    print("="*75)
else:
    print("WARNING: Validator reported issues. Check output above.")
