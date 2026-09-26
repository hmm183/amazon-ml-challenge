"""
test_real_pipeline.py
Runs the end-to-end entity resolution pipeline on 2,000 REAL Source 1 entities
against 506,000 real S2+S3 records.
Measures real Macro F_0.5, Precision, Recall, and Singleton accuracy on real data.
"""
import sys
import time
import json
from pathlib import Path
import polars as pl
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _p in [
    PROJECT_ROOT / "code" / "business_entity_resolution",
    PROJECT_ROOT / "evaluation_and_audits",
    PROJECT_ROOT / "approaches" / "01_blocking_and_features",
    PROJECT_ROOT / "approaches" / "02_lightgbm_pipeline",
]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
REPO_SRC = PROJECT_ROOT / "code" / "business_entity_resolution"

from src.preprocess import preprocess_dataframe
from src.blocking import run_blocking
from src.features import compute_pairwise_features
from src.train import label_candidate_features, train_lightgbm_model, optimize_macro_f05_threshold, FEATURE_COLUMNS
from independent_evaluator import evaluate_entity_resolution_independent

t_start = time.perf_counter()
print("[*] Loading real S1 sample and Ground Truth...")
s1_real = pl.read_csv("student_resource/dataset/train/train_source1.tsv", separator="\t", n_rows=2000)
s1_ids = set(s1_real["entity_id"])

gt_matches = (
    pl.scan_csv("student_resource/dataset/train/train_ground_truth.tsv", separator="\t")
    .filter(pl.col("source1_entity_id").is_in(s1_ids))
    .collect()
)

gt_map = {}
total_true_links = 0
all_match_ids = set()

for r in gt_matches.iter_rows(named=True):
    s1_id = r["source1_entity_id"]
    raw = r["matched_entity_ids"]
    if raw and str(raw).strip() and str(raw) != "null":
        ids = {x.strip() for x in str(raw).split(",") if x.strip()}
        gt_map[s1_id] = ids
        total_true_links += len(ids)
        all_match_ids.update(ids)
    else:
        gt_map[s1_id] = set()

for s1_id in s1_ids:
    if s1_id not in gt_map:
        gt_map[s1_id] = set()

target_s2 = {x for x in all_match_ids if x.startswith("S2-")}
target_s3 = {x for x in all_match_ids if x.startswith("S3-")}

# Load S2 and S3 pool
s2_targets = pl.scan_csv("student_resource/dataset/train/train_source2.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s2)).collect()
s3_targets = pl.scan_csv("student_resource/dataset/train/train_source3.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s3)).collect()
s2_bg = pl.read_csv("student_resource/dataset/train/train_source2.tsv", separator="\t", n_rows=250000)
s3_bg = pl.read_csv("student_resource/dataset/train/train_source3.tsv", separator="\t", n_rows=250000)

df_s2 = pl.concat([s2_targets, s2_bg]).unique(subset=["entity_id"])
df_s3 = pl.concat([s3_targets, s3_bg]).unique(subset=["entity_id"])
df_s23 = pl.concat([df_s2, df_s3], how="vertical_relaxed")

# Preprocessing
p_s1 = preprocess_dataframe(s1_real)
p_s2 = preprocess_dataframe(df_s2)
p_s3 = preprocess_dataframe(df_s3)
p_s23 = pl.concat([p_s2, p_s3], how="vertical_relaxed")

# Train / Validation Split (75% Train = 1500 entities, 25% Held-out Val = 500 entities)
np.random.seed(42)
shuffled_s1 = np.random.permutation(sorted(list(s1_ids)))
val_s1_ids = set(shuffled_s1[:500])
tr_s1_ids = set(shuffled_s1[500:])

s1_tr = p_s1.filter(pl.col("entity_id").is_in(tr_s1_ids))
s1_val = p_s1.filter(pl.col("entity_id").is_in(val_s1_ids))
gt_tr = {k: v for k, v in gt_map.items() if k in tr_s1_ids}
gt_val = {k: v for k, v in gt_map.items() if k in val_s1_ids}

print(f"[*] Train S1: {len(s1_tr)} entities | Val S1: {len(s1_val)} entities")

# Blocking
print("[*] Running blocking...")
cand_tr = run_blocking(s1_tr, p_s2, p_s3, top_k=25)
cand_val = run_blocking(s1_val, p_s2, p_s3, top_k=25)

val_cand_dict = {}
for r in cand_val.iter_rows(named=True):
    val_cand_dict.setdefault(r["source1_entity_id"], set()).add(r["candidate_entity_id"])

from src.evaluate import compute_blocking_recall
b_val_recall = compute_blocking_recall(val_cand_dict, gt_val)
print(f"[+] Held-out Validation Blocking Recall: {b_val_recall['blocking_recall']*100:.2f}%")

# Feature extraction
print("[*] Computing features...")
feats_tr = label_candidate_features(compute_pairwise_features(cand_tr, s1_tr, p_s23), gt_tr)
feats_val = label_candidate_features(compute_pairwise_features(cand_val, s1_val, p_s23), gt_val)

# Model training
print("[*] Training LightGBM...")
model = train_lightgbm_model(feats_tr, feats_val)

# Threshold tuning on validation
best_thresh, best_f05, best_val_metrics = optimize_macro_f05_threshold(
    model, feats_val, gt_val, val_s1_ids
)

# Independent evaluation
X_val = feats_val.select(FEATURE_COLUMNS).to_numpy()
probs = model.predict_proba(X_val)[:, 1]
scored = feats_val.select(["source1_entity_id", "candidate_entity_id"]).with_columns(pl.Series("prob", probs))
passed = scored.filter(pl.col("prob") >= best_thresh)
grouped = passed.group_by("source1_entity_id").agg(pl.col("candidate_entity_id").unique().alias("preds"))
preds_map = {r["source1_entity_id"]: ",".join(r["preds"]) for r in grouped.iter_rows(named=True)}

gt_tmp = "real_gt_val.tsv"
pred_tmp = "real_pred_val.tsv"
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": ",".join(gt_val.get(s, set()))} for s in sorted(list(val_s1_ids))]).write_csv(gt_tmp, separator="\t", quote_style="never")
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": preds_map.get(s, "")} for s in sorted(list(val_s1_ids))]).write_csv(pred_tmp, separator="\t", quote_style="never")

indep = evaluate_entity_resolution_independent(gt_tmp, pred_tmp)
Path(gt_tmp).unlink(missing_ok=True)
Path(pred_tmp).unlink(missing_ok=True)

elapsed = time.perf_counter() - t_start

real_summary = {
    "train_s1_entities": len(s1_tr),
    "val_s1_entities": len(s1_val),
    "s2_candidate_pool": len(df_s2),
    "s3_candidate_pool": len(df_s3),
    "total_candidate_pool": len(df_s23),
    "blocking_recall": float(b_val_recall["blocking_recall"]),
    "macro_f05": float(indep["macro_f05"]),
    "precision": float(indep["macro_precision"]),
    "recall": float(indep["macro_recall"]),
    "singleton_accuracy": float(indep["singleton_accuracy"]),
    "optimal_threshold": float(best_thresh),
    "runtime_seconds": float(elapsed)
}

with open(str(Path(__file__).resolve().parent / "results" / "real_dataset_benchmark_results.json"), "w", encoding="utf-8") as f:
    json.dump(real_summary, f, indent=2)

print("\n" + "="*60)
print("REAL COMPETITION DATASET BENCHMARK RESULTS:")
print(f"  Validation S1 Entities: {real_summary['val_s1_entities']}")
print(f"  Candidate Search Pool:  {real_summary['total_candidate_pool']:,} records")
print(f"  Blocking Recall:        {real_summary['blocking_recall']*100:.2f}%")
print(f"  Macro F_0.5 Score:      {real_summary['macro_f05']*100:.2f}%")
print(f"  Macro Precision:        {real_summary['precision']*100:.2f}%")
print(f"  Macro Recall:           {real_summary['recall']*100:.2f}%")
print(f"  Singleton Accuracy:     {real_summary['singleton_accuracy']*100:.2f}%")
print(f"  Selected Threshold:     {real_summary['optimal_threshold']:.3f}")
print(f"  Total Runtime:          {real_summary['runtime_seconds']:.2f}s")
print("="*60)
