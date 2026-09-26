"""
test_source_independent_margin.py
Runs 3-way leakage free evaluation with source-partitioned margin ranking.
"""
import sys
import time
import json
import re
from pathlib import Path
import polars as pl
import numpy as np
import lightgbm as lgb
from rapidfuzz import fuzz, distance
from text_unidecode import unidecode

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
from src.blocking import block_country_partition
from independent_evaluator import evaluate_entity_resolution_independent

N_S1 = 8000
print(f"[*] Loading {N_S1} real S1 entities and ground truth...")

s1_real = pl.read_csv("student_resource/dataset/train/train_source1.tsv", separator="\t", n_rows=N_S1)
s1_ids = set(s1_real["entity_id"])

gt_matches = (
    pl.scan_csv("student_resource/dataset/train/train_ground_truth.tsv", separator="\t")
    .filter(pl.col("source1_entity_id").is_in(s1_ids))
    .collect()
)

gt_map = {}
all_match_ids = set()
for r in gt_matches.iter_rows(named=True):
    s1_id = r["source1_entity_id"]
    raw = r["matched_entity_ids"]
    if raw and str(raw).strip() and str(raw) != "null":
        ids = {x.strip() for x in str(raw).split(",") if x.strip()}
        gt_map[s1_id] = ids
        all_match_ids.update(ids)
    else:
        gt_map[s1_id] = set()

for s1_id in s1_ids:
    if s1_id not in gt_map:
        gt_map[s1_id] = set()

target_s2 = {x for x in all_match_ids if x.startswith("S2-")}
target_s3 = {x for x in all_match_ids if x.startswith("S3-")}

s2_targets = pl.scan_csv("student_resource/dataset/train/train_source2.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s2)).collect()
s3_targets = pl.scan_csv("student_resource/dataset/train/train_source3.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s3)).collect()
s2_bg = pl.read_csv("student_resource/dataset/train/train_source2.tsv", separator="\t", n_rows=250000)
s3_bg = pl.read_csv("student_resource/dataset/train/train_source3.tsv", separator="\t", n_rows=250000)

df_s2 = pl.concat([s2_targets, s2_bg]).unique(subset=["entity_id"])
df_s3 = pl.concat([s3_targets, s3_bg]).unique(subset=["entity_id"])

from run_complete_high_performance_benchmark import (
    preprocess_enhanced, generate_candidates, build_complete_features,
    label_df, ALL_FEATURES
)

p_s1 = preprocess_enhanced(s1_real)
p_s2 = preprocess_enhanced(df_s2)
p_s3 = preprocess_enhanced(df_s3)
p_s23 = pl.concat([p_s2, p_s3], how="vertical_relaxed")

# Strict 3-Way Leakage-Free Entity Split (60% Train, 20% Val, 20% Frozen Test)
np.random.seed(42)
all_ids_sorted = sorted(list(s1_ids))
shuffled = np.random.permutation(all_ids_sorted)
n_tot = len(shuffled)
n_tr = int(0.60 * n_tot)
n_v = int(0.20 * n_tot)

train_ids = set(shuffled[:n_tr])
val_ids = set(shuffled[n_tr:n_tr + n_v])
test_ids = set(shuffled[n_tr + n_v:])

print(f"[*] Leakage-Free Split: {len(train_ids)} Train | {len(val_ids)} Validation | {len(test_ids)} Frozen Test")

s1_train = p_s1.filter(pl.col("entity_id").is_in(train_ids))
s1_val = p_s1.filter(pl.col("entity_id").is_in(val_ids))
s1_test = p_s1.filter(pl.col("entity_id").is_in(test_ids))

cand_tr = generate_candidates(s1_train, k=30)
cand_val = generate_candidates(s1_val, k=30)
cand_test = generate_candidates(s1_test, k=30)

f_tr = label_df(build_complete_features(cand_tr, s1_train, p_s23), gt_map)
f_val = label_df(build_complete_features(cand_val, s1_val, p_s23), gt_map)
f_test = label_df(build_complete_features(cand_test, s1_test, p_s23), gt_map)

X_tr = f_tr.select(ALL_FEATURES).to_numpy()
y_tr = f_tr["label"].to_numpy()
X_v = f_val.select(ALL_FEATURES).to_numpy()
y_v = f_val["label"].to_numpy()
X_te = f_test.select(ALL_FEATURES).to_numpy()
y_te = f_test["label"].to_numpy()

print(f"[*] Training High-Capacity LightGBM on {len(X_tr):,} pairs...")
model = lgb.LGBMClassifier(
    objective="binary",
    metric="binary_logloss",
    learning_rate=0.035,
    num_leaves=110,
    max_depth=12,
    min_child_samples=20,
    subsample=0.85,
    colsample_bytree=0.85,
    n_estimators=1000,
    random_state=42,
    verbose=-1,
    n_jobs=-1
)
model.fit(X_tr, y_tr, eval_set=[(X_v, y_v)], callbacks=[lgb.early_stopping(40, verbose=False)])

# Compute Source-Independent Margins on Validation Set
val_probs = model.predict_proba(X_v)[:, 1]
f_val_scored = f_val.select(["source1_entity_id", "candidate_entity_id", "is_s2"]).with_columns(pl.Series("prob", val_probs))

f_val_scored = f_val_scored.with_columns([
    pl.col("prob").max().over("source1_entity_id").alias("entity_max_prob"),
    pl.col("prob").max().over(["source1_entity_id", "is_s2"]).alias("source_max_prob")
])
f_val_scored = f_val_scored.with_columns([
    (pl.col("prob") - pl.col("source_max_prob")).alias("margin_source")
])

print("\n[*] Grid Searching Source-Partitioned Decision Boundary on Validation Set...")
gt_val = {k: v for k, v in gt_map.items() if k in val_ids}
gt_v_tmp = "tmp_src_val_gt.tsv"
pred_v_tmp = "tmp_src_val_pred.tsv"
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": ",".join(gt_val.get(s, set()))} for s in sorted(list(val_ids))]).write_csv(gt_v_tmp, separator="\t", quote_style="never")

best_score = 0.0
best_params = {}

for base_t in [0.35, 0.40, 0.45, 0.50, 0.55]:
    for margin_d in [-0.25, -0.20, -0.15, -0.10, 0.0]:
        for s_gate in [0.40, 0.50, 0.55, 0.60]:
            passed = f_val_scored.filter(
                (pl.col("prob") >= base_t) &
                (pl.col("margin_source") >= margin_d) &
                (pl.col("entity_max_prob") >= s_gate)
            )
            grouped = passed.group_by("source1_entity_id").agg(pl.col("candidate_entity_id").unique().alias("preds"))
            preds_map = {r["source1_entity_id"]: ",".join(r["preds"]) for r in grouped.iter_rows(named=True)}
            pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": preds_map.get(s, "")} for s in sorted(list(val_ids))]).write_csv(pred_v_tmp, separator="\t", quote_style="never")
            res = evaluate_entity_resolution_independent(gt_v_tmp, pred_v_tmp)
            if res["macro_f05"] > best_score:
                best_score = res["macro_f05"]
                best_params = {
                    "base_thresh": base_t,
                    "margin_delta": margin_d,
                    "singleton_gate": s_gate,
                    "val_f05": res["macro_f05"],
                    "val_prec": res["macro_precision"],
                    "val_rec": res["macro_recall"],
                    "val_sing": res["singleton_accuracy"]
                }

Path(gt_v_tmp).unlink(missing_ok=True)
Path(pred_v_tmp).unlink(missing_ok=True)

print(f"[+] Optimal Validation Parameters:")
print(f"    base_thresh:    {best_params['base_thresh']}")
print(f"    margin_delta:   {best_params['margin_delta']}")
print(f"    singleton_gate: {best_params['singleton_gate']}")
print(f"    Validation Macro F_0.5: {best_params['val_f05']*100:.2f}% (P: {best_params['val_prec']*100:.2f}%, R: {best_params['val_rec']*100:.2f}%, Sing: {best_params['val_sing']*100:.2f}%)")

# Apply to FROZEN UNTOUCHED TEST SET
print("\n[*] Evaluating on FROZEN UNTOUCHED TEST SET (Single Pass)...")
te_probs = model.predict_proba(X_te)[:, 1]
f_te_scored = f_test.select(["source1_entity_id", "candidate_entity_id", "is_s2"]).with_columns(pl.Series("prob", te_probs))
f_te_scored = f_te_scored.with_columns([
    pl.col("prob").max().over("source1_entity_id").alias("entity_max_prob"),
    pl.col("prob").max().over(["source1_entity_id", "is_s2"]).alias("source_max_prob")
])
f_te_scored = f_te_scored.with_columns([
    (pl.col("prob") - pl.col("source_max_prob")).alias("margin_source")
])

test_passed = f_te_scored.filter(
    (pl.col("prob") >= best_params["base_thresh"]) &
    (pl.col("margin_source") >= best_params["margin_delta"]) &
    (pl.col("entity_max_prob") >= best_params["singleton_gate"])
)
test_grouped = test_passed.group_by("source1_entity_id").agg(pl.col("candidate_entity_id").unique().alias("preds"))
test_preds_map = {r["source1_entity_id"]: ",".join(r["preds"]) for r in test_grouped.iter_rows(named=True)}

gt_test = {k: v for k, v in gt_map.items() if k in test_ids}
gt_t_tmp = "tmp_src_test_gt.tsv"
pred_t_tmp = "tmp_src_test_pred.tsv"
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": ",".join(gt_test.get(s, set()))} for s in sorted(list(test_ids))]).write_csv(gt_t_tmp, separator="\t", quote_style="never")
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": test_preds_map.get(s, "")} for s in sorted(list(test_ids))]).write_csv(pred_t_tmp, separator="\t", quote_style="never")

final_test_res = evaluate_entity_resolution_independent(gt_t_tmp, pred_t_tmp)
Path(gt_t_tmp).unlink(missing_ok=True)
Path(pred_t_tmp).unlink(missing_ok=True)

print("="*60)
print("STRICT LEAKAGE-FREE TEST RESULTS ON REAL COMPETITION DATA:")
print(f"  Test S1 Entities:     {len(test_ids):,}")
print(f"  Candidate Search Pool:{len(df_s2) + len(df_s3):,} records")
print(f"  Macro F_0.5 Score:    {final_test_res['macro_f05']*100:.2f}%")
print(f"  Macro Precision:      {final_test_res['macro_precision']*100:.2f}%")
print(f"  Macro Recall:         {final_test_res['macro_recall']*100:.2f}%")
print(f"  Singleton Accuracy:   {final_test_res['singleton_accuracy']*100:.2f}%")
print("="*60)
