"""
audit_reproduce.py
Executes Part 3 & Part 4:
1. Verifies exact hyperparameters in code (BLOCKING_TOP_K, etc.)
2. Runs the original repository pipeline with timing and memory tracking.
3. Saves validation predictions.
4. Evaluates predictions with independent_evaluator.py (Part 4) and compares with repo score.
"""
import os
import sys
import time
import tracemalloc
import json
from pathlib import Path
import psutil
import polars as pl
import numpy as np

# Ensure code is importable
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

from src.config import BLOCKING_TOP_K, LGBM_PARAMS, SAMPLE_DIR
from src.preprocess import preprocess_dataframe
from src.blocking import run_blocking
from src.features import compute_pairwise_features
from src.evaluate import parse_ground_truth, compute_blocking_recall
from src.train import label_candidate_features, train_lightgbm_model, optimize_macro_f05_threshold, FEATURE_COLUMNS
from independent_evaluator import evaluate_entity_resolution_independent

print("=== PART 3 & 4: REPRODUCTION & INDEPENDENT EVALUATION ===")
print(f"[*] Verified code parameter: BLOCKING_TOP_K = {BLOCKING_TOP_K}")
print(f"[*] Verified code LightGBM params: {json.dumps(LGBM_PARAMS, indent=2)}")

# Start memory and time tracking
tracemalloc.start()
start_time = time.perf_counter()
process = psutil.Process(os.getpid())
initial_ram_mb = process.memory_info().rss / (1024 * 1024)

# 1. Preprocess
t0 = time.perf_counter()
s1_train = preprocess_dataframe(str(SAMPLE_DIR / "train" / "train_source1.tsv"))
s2_train = preprocess_dataframe(str(SAMPLE_DIR / "train" / "train_source2.tsv"))
s3_train = preprocess_dataframe(str(SAMPLE_DIR / "train" / "train_source3.tsv"))
s23_train = pl.concat([s2_train, s3_train], how="vertical_relaxed")
gt_dict, all_train_s1 = parse_ground_truth(str(SAMPLE_DIR / "train" / "train_ground_truth.tsv"))

# 2. Split
all_s1_list = sorted(list(all_train_s1))
np.random.seed(42)
shuffled_s1 = np.random.permutation(all_s1_list)
val_size = int(len(shuffled_s1) * 0.25)
val_s1_ids = set(shuffled_s1[:val_size])
train_s1_ids = set(shuffled_s1[val_size:])

s1_tr = s1_train.filter(pl.col("entity_id").is_in(train_s1_ids))
s1_val = s1_train.filter(pl.col("entity_id").is_in(val_s1_ids))
gt_tr = {k: v for k, v in gt_dict.items() if k in train_s1_ids}
gt_val = {k: v for k, v in gt_dict.items() if k in val_s1_ids}

# 3. Blocking
cand_train = run_blocking(s1_tr, s2_train, s3_train, top_k=BLOCKING_TOP_K)
cand_val = run_blocking(s1_val, s2_train, s3_train, top_k=BLOCKING_TOP_K)

val_cand_dict = {}
for r in cand_val.iter_rows(named=True):
    val_cand_dict.setdefault(r["source1_entity_id"], set()).add(r["candidate_entity_id"])
blocking_audit = compute_blocking_recall(val_cand_dict, gt_val)

# 4. Features
train_feats = compute_pairwise_features(cand_train, s1_tr, s23_train)
train_feats = label_candidate_features(train_feats, gt_tr)
val_feats = compute_pairwise_features(cand_val, s1_val, s23_train)
val_feats = label_candidate_features(val_feats, gt_val)

n_pos = (train_feats["label"] == 1).sum()
n_neg = (train_feats["label"] == 0).sum()

# 5. Train
model = train_lightgbm_model(train_feats, val_feats)
best_thresh, repo_macro_f05, best_metrics = optimize_macro_f05_threshold(
    model, val_feats, gt_val, val_s1_ids
)

# 6. Generate Validation Predictions for Independent Evaluator
X_val = val_feats.select(FEATURE_COLUMNS).to_numpy()
probs = model.predict_proba(X_val)[:, 1]
scored_val = val_feats.select([
    "source1_entity_id",
    "candidate_entity_id"
]).with_columns(pl.Series("prob", probs))

passed = scored_val.filter(pl.col("prob") >= best_thresh)
grouped = passed.group_by("source1_entity_id").agg(pl.col("candidate_entity_id").unique().alias("preds"))
preds_map = {r["source1_entity_id"]: ",".join(r["preds"]) for r in grouped.iter_rows(named=True)}

# Write to val_predictions_reproduced.tsv
val_pred_rows = []
for s1 in sorted(list(val_s1_ids)):
    val_pred_rows.append({"source1_entity_id": s1, "matched_entity_ids": preds_map.get(s1, "")})

val_pred_df = pl.DataFrame(val_pred_rows)
val_pred_df.write_csv("val_predictions_reproduced.tsv", separator="\t", quote_style="never")

# Also write validation ground truth slice
val_gt_rows = []
for s1 in sorted(list(val_s1_ids)):
    val_gt_rows.append({"source1_entity_id": s1, "matched_entity_ids": ",".join(gt_val.get(s1, set()))})
val_gt_df = pl.DataFrame(val_gt_rows)
val_gt_df.write_csv("val_ground_truth_reproduced.tsv", separator="\t", quote_style="never")

# Stop time and memory
elapsed_time = time.perf_counter() - start_time
current_ram, peak_tracemalloc = tracemalloc.get_traced_memory()
tracemalloc.stop()
peak_ram_mb = process.memory_info().rss / (1024 * 1024)

# Run Independent Evaluator (Part 4)
indep_metrics = evaluate_entity_resolution_independent("val_ground_truth_reproduced.tsv", "val_predictions_reproduced.tsv")

repro_summary = {
    "BLOCKING_TOP_K": BLOCKING_TOP_K,
    "train_entities": len(s1_tr),
    "val_entities": len(s1_val),
    "cand_pairs_train": len(cand_train),
    "cand_pairs_val": len(cand_val),
    "pos_pairs_train": int(n_pos),
    "neg_pairs_train": int(n_neg),
    "blocking_recall": float(blocking_audit["blocking_recall"]),
    "selected_threshold": float(best_thresh),
    "runtime_seconds": float(elapsed_time),
    "peak_ram_mb": float(peak_ram_mb),
    "repo_reported_macro_f05": float(repo_macro_f05),
    "repo_val_precision": float(best_metrics["mean_precision"]),
    "repo_val_recall": float(best_metrics["mean_recall"]),
    "repo_singleton_accuracy": float(best_metrics["singleton_accuracy"]),
    "independent_metrics": indep_metrics,
    "score_difference": float(abs(repo_macro_f05 - indep_metrics["macro_f05"]))
}

with open(str(Path(__file__).resolve().parent / "results" / "reproduction_audit_results.json"), "w", encoding="utf-8") as f:
    json.dump(repro_summary, f, indent=2)

print("\n[+] Reproduction & Independent Evaluation Complete!")
print(f"    Repository Claimed/Reproduced: {repo_macro_f05*100:.2f}%")
print(f"    Independent Evaluator Score:   {indep_metrics['macro_f05']*100:.2f}%")
print(f"    Absolute Difference:           {repro_summary['score_difference']*100:.4f} percentage points")
