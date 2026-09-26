"""
generate_full_submission_v2.py
==============================
Production submission generator for Amazon ML Challenge 2026.
Generates matching_results.tsv and candidate_pairs.tsv for all 1,732,544 test entities.

Architecture:
  1. Pre-fit Word TF-IDF vectorizers ONCE per country on S2+S3 corpus
  2. Block S1 chunks against pre-computed S2/S3 matrices (fast transform + sp_matmul_topn)
  3. LightGBM scoring on tabular pairwise features
  4. XLM-RoBERTa GPU rescoring on borderline candidates (P_lgbm >= 0.12)
  5. Calibrated 3-stage decision engine (tau=0.45, delta=-0.25, gate=0.64)
  6. Stream results directly to disk

Estimated runtime: ~2-3 hours on RTX 4060 + 20-thread CPU.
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
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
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
XLM_ALPHA = 0.35
XLM_GATE = 0.12  # Only rescore candidates with P_lgbm >= this
MODEL_NAME = "FacebookAI/xlm-roberta-base"
CHECKPOINT_PATH = Path("code/business_entity_resolution/src/best_xlm_roberta.pt")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 75, flush=True)
print("[*] Full Production Submission Generator v2 (1,732,544 Test Records)", flush=True)
print(f"[*] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
print(f"[*] Output: {OUT_MATCHING} & {OUT_CANDIDATES}", flush=True)
print("=" * 75, flush=True)

# =============================================================================
# 1. Train LightGBM
# =============================================================================
print("\n[Step 1/5] Training 255-leaf LightGBM Model...", flush=True)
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
# 2. Load XLM-RoBERTa
# =============================================================================
print("\n[Step 2/5] Loading XLM-RoBERTa checkpoint...", flush=True)
t0 = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
roberta_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1)
roberta_model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
roberta_model.to(device)
roberta_model.eval()
print(f"[+] XLM-RoBERTa loaded in {time.perf_counter() - t0:.2f}s", flush=True)

# =============================================================================
# 3. Initialize Output Files
# =============================================================================
print("\n[Step 3/5] Initializing output TSV files...", flush=True)
with open(OUT_MATCHING, "w", encoding="utf-8") as f_m, open(OUT_CANDIDATES, "w", encoding="utf-8") as f_c:
    f_m.write("source1_entity_id\tmatched_entity_ids\n")
    f_c.write("source1_entity_id\tcandidate_entity_ids\n")

# =============================================================================
# 4. Country-by-Country Chunked Inference
# =============================================================================
print("\n[Step 4/5] Running Country-by-Country Inference...", flush=True)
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

    # Build text maps for XLM-RoBERTa (raw text lookup)
    t_txt = time.perf_counter()
    s1_text_map = {}
    for r in s1_raw.iter_rows(named=True):
        eid = r["entity_id"]
        name = str(r.get("business_name", "") or "").strip()
        addr = str(r.get("business_address", "") or "").strip()
        ctry = str(r.get("country", "") or "").strip()
        s1_text_map[eid] = f"[NAME] {name} [ADDR] {addr} [COUNTRY] {ctry}"

    s23_text_map = {}
    for r in s2_raw.iter_rows(named=True):
        eid = r["entity_id"]
        name = str(r.get("business_name", "") or "").strip()
        addr = str(r.get("business_address", "") or "").strip()
        ctry = str(r.get("country", "") or "").strip()
        s23_text_map[eid] = f"[NAME] {name} [ADDR] {addr} [COUNTRY] {ctry}"
    for r in s3_raw.iter_rows(named=True):
        eid = r["entity_id"]
        name = str(r.get("business_name", "") or "").strip()
        addr = str(r.get("business_address", "") or "").strip()
        ctry = str(r.get("country", "") or "").strip()
        s23_text_map[eid] = f"[NAME] {name} [ADDR] {addr} [COUNTRY] {ctry}"
    print(f"[+] Built text maps in {time.perf_counter() - t_txt:.2f}s", flush=True)

    del s2_raw, s3_raw
    gc.collect()

    # Pre-fit Word TF-IDF on S2+S3 ONCE
    t_vec = time.perf_counter()
    name_col = "name_combined" if "name_combined" in p_s2.columns else "clean_name"

    vec_full = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_df=0.15, sublinear_tf=True)
    vec_name = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_df=0.15, sublinear_tf=True)
    vec_addr = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_df=0.15, sublinear_tf=True)

    # Fit on full S2+S3 corpus
    vec_full.fit(p_s23["text_full"].to_list())
    vec_name.fit(p_s23[name_col].to_list())
    vec_addr.fit(p_s23["clean_addr"].to_list())

    # Pre-compute S2 and S3 matrices
    X_s2_full = vec_full.transform(p_s2["text_full"].to_list()).tocsr()
    X_s2_name = vec_name.transform(p_s2[name_col].to_list()).tocsr()
    X_s2_addr = vec_addr.transform(p_s2["clean_addr"].to_list()).tocsr()
    X_s2_full_T = X_s2_full.T.tocsr()
    X_s2_name_T = X_s2_name.T.tocsr()
    X_s2_addr_T = X_s2_addr.T.tocsr()

    X_s3_full = vec_full.transform(p_s3["text_full"].to_list()).tocsr()
    X_s3_name = vec_name.transform(p_s3[name_col].to_list()).tocsr()
    X_s3_addr = vec_addr.transform(p_s3["clean_addr"].to_list()).tocsr()
    X_s3_full_T = X_s3_full.T.tocsr()
    X_s3_name_T = X_s3_name.T.tocsr()
    X_s3_addr_T = X_s3_addr.T.tocsr()

    s2_ids = p_s2["entity_id"].to_numpy()
    s3_ids = p_s3["entity_id"].to_numpy()
    print(f"[+] Pre-fitted 3 vectorizers and projected S2+S3 in {time.perf_counter() - t_vec:.2f}s", flush=True)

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

        # ---- BLOCKING: Transform S1 chunk + sp_matmul_topn (fast) ----
        X_s1_full = vec_full.transform(p_s1_chunk["text_full"].to_list())
        X_s1_name = vec_name.transform(p_s1_chunk[name_col].to_list())
        X_s1_addr = vec_addr.transform(p_s1_chunk["clean_addr"].to_list())

        # Block against S2
        sim_s2_full = sp_matmul_topn(X_s1_full, X_s2_full_T, top_n=20, threshold=0.14, n_threads=16)
        sim_s2_name = sp_matmul_topn(X_s1_name, X_s2_name_T, top_n=15, threshold=0.15, n_threads=16)
        sim_s2_addr = sp_matmul_topn(X_s1_addr, X_s2_addr_T, top_n=10, threshold=0.18, n_threads=16)
        sim_s2 = sim_s2_full.maximum(sim_s2_name * 0.90).maximum(sim_s2_addr * 0.85).tocoo()

        cands_s2 = pl.DataFrame({
            "source1_entity_id": s1_ids_np[sim_s2.row],
            "candidate_entity_id": s2_ids[sim_s2.col],
            "blocking_score": sim_s2.data.astype(np.float32)
        }).sort(["source1_entity_id", "blocking_score"], descending=[False, True]).group_by("source1_entity_id").head(20)

        # Block against S3
        sim_s3_full = sp_matmul_topn(X_s1_full, X_s3_full_T, top_n=20, threshold=0.14, n_threads=16)
        sim_s3_name = sp_matmul_topn(X_s1_name, X_s3_name_T, top_n=15, threshold=0.15, n_threads=16)
        sim_s3_addr = sp_matmul_topn(X_s1_addr, X_s3_addr_T, top_n=10, threshold=0.18, n_threads=16)
        sim_s3 = sim_s3_full.maximum(sim_s3_name * 0.90).maximum(sim_s3_addr * 0.85).tocoo()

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
            probs_lgbm = lgb_model.predict_proba(X_chunk)[:, 1]

            # ---- XLM-RoBERTa RESCORE (borderline only) ----
            t_xlm = time.perf_counter()
            active_mask = probs_lgbm >= XLM_GATE
            n_active = int(active_mask.sum())
            final_probs = probs_lgbm.copy()

            if n_active > 0:
                active_s1_ids = feats_chunk.filter(active_mask)["source1_entity_id"].to_list()
                active_cand_ids = feats_chunk.filter(active_mask)["candidate_entity_id"].to_list()

                s1_texts = [s1_text_map.get(sid, "") for sid in active_s1_ids]
                cand_texts = [s23_text_map.get(cid, "") for cid in active_cand_ids]

                xlm_probs = []
                batch_size = 64
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        for i in range(0, len(s1_texts), batch_size):
                            b_s1 = s1_texts[i:i+batch_size]
                            b_cand = cand_texts[i:i+batch_size]
                            encoded = tokenizer(b_s1, b_cand, padding="max_length", truncation=True, max_length=128, return_tensors="pt")
                            input_ids = encoded["input_ids"].to(device)
                            attn_mask = encoded["attention_mask"].to(device)
                            logits = roberta_model(input_ids=input_ids, attention_mask=attn_mask).logits.squeeze(-1)
                            probs = torch.sigmoid(logits).cpu().numpy()
                            xlm_probs.extend(probs)

                xlm_probs = np.array(xlm_probs)
                blended = XLM_ALPHA * xlm_probs + (1.0 - XLM_ALPHA) * probs_lgbm[active_mask]
                final_probs[active_mask] = blended

            t_xlm_elapsed = time.perf_counter() - t_xlm

            # ---- DECISION ENGINE ----
            preds_chunk = apply_decision_boundary(
                feats_chunk, final_probs,
                base_t=0.45, margin_d=-0.25, s_gate=0.64,
                all_s1_ids=set(chunk_s1_ids)
            )
        else:
            preds_chunk = {s1: set() for s1 in chunk_s1_ids}
            n_active = 0
            t_xlm_elapsed = 0.0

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
        print(f"  [{country}] Chunk {chunk_idx+1:2d}/{n_chunks} | {len(chunk_s1_ids):,} ent | {len(cands_chunk):,} cands | {n_active:,} GPU | Block:{t_block:.1f}s Feat:{t_feat_elapsed:.1f}s XLM:{t_xlm_elapsed:.1f}s Total:{elapsed_ch:.1f}s | Done: {total_entities:,}/{1732544:,} ({total_entities/1732544*100:.1f}%)", flush=True)

        del s1_chunk_raw, p_s1_chunk, cands_s2, cands_s3, cands_chunk, feats_chunk, preds_chunk, cands_by_ent
        gc.collect()

    print(f"[+] Completed {country} ({n_s1:,} entities) in {(time.perf_counter() - c_start)/60:.2f} mins.", flush=True)

    # Free country data
    del s1_raw, p_s2, p_s3, p_s23, s1_text_map, s23_text_map
    del X_s2_full, X_s2_name, X_s2_addr, X_s2_full_T, X_s2_name_T, X_s2_addr_T
    del X_s3_full, X_s3_name, X_s3_addr, X_s3_full_T, X_s3_name_T, X_s3_addr_T
    gc.collect()

print(f"\n{'='*75}", flush=True)
print(f"[+] Full 1.73M Test Inference Finished in {(time.perf_counter() - total_start)/60:.2f} mins!", flush=True)
print(f"{'='*75}", flush=True)

# =============================================================================
# 5. Validate
# =============================================================================
print("\n[Step 5/5] Validating Generated Submission Files...", flush=True)

with open(OUT_MATCHING, "r", encoding="utf-8") as f:
    match_rows = sum(1 for _ in f) - 1

with open(OUT_CANDIDATES, "r", encoding="utf-8") as f:
    cand_rows = sum(1 for _ in f) - 1

print(f"[*] matching_results.tsv rows: {match_rows:,} (Expected: 1,732,544)", flush=True)
print(f"[*] candidate_pairs.tsv  rows: {cand_rows:,} (Expected: 1,732,544)", flush=True)

assert match_rows == 1732544, f"Mismatch in matching rows: {match_rows} != 1732544"
assert cand_rows == 1732544, f"Mismatch in candidate rows: {cand_rows} != 1732544"

print("[+] Row counts exactly match 1,732,544!", flush=True)

# Run official validator
print("\n[*] Executing official validate_submission.py...", flush=True)
import subprocess
val_script = Path("student_resource/utils/validate_submission.py")
val_cmd = f"python {val_script} --matching {OUT_MATCHING} --candidate {OUT_CANDIDATES} --test-dir {TEST_DIR} --check-ids"
print(f"[*] Running: {val_cmd}", flush=True)

res = subprocess.run(val_cmd, shell=True, capture_output=True, text=True)
print("\n--- Official Validator Output ---", flush=True)
print(res.stdout, flush=True)
if res.stderr:
    print(res.stderr, flush=True)

if res.returncode == 0:
    print("\n" + "="*75, flush=True)
    print("SUCCESS! Official Submission Files Generated and Verified 100% PASS.", flush=True)
    print(f"  1. matching_results.tsv: {OUT_MATCHING}", flush=True)
    print(f"  2. candidate_pairs.tsv:  {OUT_CANDIDATES}", flush=True)
    print("="*75, flush=True)
else:
    print("WARNING: Validator reported issues. Check output above.", flush=True)
