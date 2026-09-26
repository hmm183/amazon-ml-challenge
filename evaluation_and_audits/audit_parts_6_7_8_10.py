"""
audit_parts_6_7_8_10.py
Executes:
- Part 6: Multi-seed validation on 5 independent seeds (42, 123, 2024, 3407, 7777)
- Part 7: Threshold tuning audit (Option A: 60% Train, 20% Thresh-tune, 20% Frozen holdout)
- Part 8: Blocking K ablation (K = 25, 50, 100, 250, 500, 1000)
- Part 10: Singleton audit
"""
import sys
import time
import json
from pathlib import Path
import numpy as np
import polars as pl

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
from src.blocking import run_blocking, block_country_partition
from src.features import compute_pairwise_features
from src.evaluate import parse_ground_truth, compute_blocking_recall
from src.train import label_candidate_features, train_lightgbm_model, optimize_macro_f05_threshold, FEATURE_COLUMNS
from independent_evaluator import evaluate_entity_resolution_independent

print("Loading and preprocessing sample dataset...")
s1 = preprocess_dataframe(str(SAMPLE_DIR / "train" / "train_source1.tsv"))
s2 = preprocess_dataframe(str(SAMPLE_DIR / "train" / "train_source2.tsv"))
s3 = preprocess_dataframe(str(SAMPLE_DIR / "train" / "train_source3.tsv"))
s23 = pl.concat([s2, s3], how="vertical_relaxed")
gt_dict, all_s1 = parse_ground_truth(str(SAMPLE_DIR / "train" / "train_ground_truth.tsv"))

all_s1_sorted = sorted(list(all_s1))

# ========================================================
# PART 6: MULTI-SEED VALIDATION (Seeds: 42, 123, 2024, 3407, 7777)
# ========================================================
print("\n=== PART 6: MULTI-SEED VALIDATION ===")
seeds = [42, 123, 2024, 3407, 7777]
seed_results = []

for seed in seeds:
    t_start = time.perf_counter()
    np.random.seed(seed)
    shuffled = np.random.permutation(all_s1_sorted)
    val_sz = int(len(shuffled) * 0.25)
    val_ids = set(shuffled[:val_sz])
    tr_ids = set(shuffled[val_sz:])

    s1_tr = s1.filter(pl.col("entity_id").is_in(tr_ids))
    s1_val = s1.filter(pl.col("entity_id").is_in(val_ids))
    gt_tr = {k: v for k, v in gt_dict.items() if k in tr_ids}
    gt_val = {k: v for k, v in gt_dict.items() if k in val_ids}

    cand_tr = run_blocking(s1_tr, s2, s3, top_k=BLOCKING_TOP_K)
    cand_val = run_blocking(s1_val, s2, s3, top_k=BLOCKING_TOP_K)

    # Blocking recall
    val_cand_map = {}
    for r in cand_val.iter_rows(named=True):
        val_cand_map.setdefault(r["source1_entity_id"], set()).add(r["candidate_entity_id"])
    b_audit = compute_blocking_recall(val_cand_map, gt_val)

    # Features
    tr_feats = label_candidate_features(compute_pairwise_features(cand_tr, s1_tr, s23), gt_tr)
    val_feats = label_candidate_features(compute_pairwise_features(cand_val, s1_val, s23), gt_val)

    # Train & tune
    model = train_lightgbm_model(tr_feats, val_feats)
    best_t, best_f05, val_m = optimize_macro_f05_threshold(model, val_feats, gt_val, val_ids)

    # Verify with independent evaluator
    X_val = val_feats.select(FEATURE_COLUMNS).to_numpy()
    probs = model.predict_proba(X_val)[:, 1]
    scored = val_feats.select(["source1_entity_id", "candidate_entity_id"]).with_columns(pl.Series("prob", probs))
    passed = scored.filter(pl.col("prob") >= best_t)
    grouped = passed.group_by("source1_entity_id").agg(pl.col("candidate_entity_id").unique().alias("preds"))
    preds_map = {r["source1_entity_id"]: ",".join(r["preds"]) for r in grouped.iter_rows(named=True)}

    # Temp files for independent evaluator
    gt_tmp = f"temp_gt_seed_{seed}.tsv"
    pred_tmp = f"temp_pred_seed_{seed}.tsv"
    
    pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": ",".join(gt_val.get(s, set()))} for s in sorted(list(val_ids))]).write_csv(gt_tmp, separator="\t", quote_style="never")
    pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": preds_map.get(s, "")} for s in sorted(list(val_ids))]).write_csv(pred_tmp, separator="\t", quote_style="never")

    indep = evaluate_entity_resolution_independent(gt_tmp, pred_tmp)
    Path(gt_tmp).unlink(missing_ok=True)
    Path(pred_tmp).unlink(missing_ok=True)

    res_entry = {
        "seed": seed,
        "precision": float(indep["macro_precision"]),
        "recall": float(indep["macro_recall"]),
        "macro_f05": float(indep["macro_f05"]),
        "singleton_accuracy": float(indep["singleton_accuracy"]),
        "blocking_recall": float(b_audit["blocking_recall"]),
        "threshold": float(best_t),
        "runtime_s": float(time.perf_counter() - t_start)
    }
    print(f"Seed {seed:4d} | P: {res_entry['precision']*100:.2f}% | R: {res_entry['recall']*100:.2f}% | F0.5: {res_entry['macro_f05']*100:.2f}% | S-Acc: {res_entry['singleton_accuracy']*100:.2f}% | B-Rec: {res_entry['blocking_recall']*100:.2f}%")
    seed_results.append(res_entry)

f05_vals = [x["macro_f05"] for x in seed_results]
mean_f05 = float(np.mean(f05_vals))
std_f05 = float(np.std(f05_vals, ddof=1))
min_f05 = float(np.min(f05_vals))
max_f05 = float(np.max(f05_vals))
# 95% CI with t-distribution (df=4, t=2.776)
ci95_lower = mean_f05 - 2.776 * (std_f05 / np.sqrt(len(seeds)))
ci95_upper = mean_f05 + 2.776 * (std_f05 / np.sqrt(len(seeds)))

part6_summary = {
    "seeds": seed_results,
    "mean_macro_f05": mean_f05,
    "std_macro_f05": std_f05,
    "min_macro_f05": min_f05,
    "max_macro_f05": max_f05,
    "ci95_lower": float(ci95_lower),
    "ci95_upper": float(ci95_upper)
}

print(f"\n--- Multi-Seed Summary ---")
print(f"Mean Macro F_0.5: {mean_f05*100:.2f}%")
print(f"Std:              {std_f05*100:.2f}%")
print(f"Min:              {min_f05*100:.2f}%")
print(f"Max:              {max_f05*100:.2f}%")
print(f"95% CI:           [{ci95_lower*100:.2f}%, {ci95_upper*100:.2f}%]")

# ========================================================
# PART 7: THRESHOLD TUNING AUDIT (Option A: 60% Train, 20% Thresh, 20% Test)
# ========================================================
print("\n=== PART 7: THRESHOLD TUNING AUDIT (3-WAY SPLIT) ===")
np.random.seed(42)
shuffled = np.random.permutation(all_s1_sorted)
n_total = len(shuffled)
n_tr = int(n_total * 0.60)
n_tune = int(n_total * 0.20)
n_test = n_total - n_tr - n_tune

tr_ids_3w = set(shuffled[:n_tr])
tune_ids_3w = set(shuffled[n_tr:n_tr+n_tune])
test_ids_3w = set(shuffled[n_tr+n_tune:])

print(f"Split sizes: Train={len(tr_ids_3w)} (60%), Thresh-Tune={len(tune_ids_3w)} (20%), Frozen-Test={len(test_ids_3w)} (20%)")

s1_tr_3w = s1.filter(pl.col("entity_id").is_in(tr_ids_3w))
s1_tune_3w = s1.filter(pl.col("entity_id").is_in(tune_ids_3w))
s1_test_3w = s1.filter(pl.col("entity_id").is_in(test_ids_3w))

gt_tr_3w = {k: v for k, v in gt_dict.items() if k in tr_ids_3w}
gt_tune_3w = {k: v for k, v in gt_dict.items() if k in tune_ids_3w}
gt_test_3w = {k: v for k, v in gt_dict.items() if k in test_ids_3w}

# Blocking
cand_tr_3w = run_blocking(s1_tr_3w, s2, s3, top_k=BLOCKING_TOP_K)
cand_tune_3w = run_blocking(s1_tune_3w, s2, s3, top_k=BLOCKING_TOP_K)
cand_test_3w = run_blocking(s1_test_3w, s2, s3, top_k=BLOCKING_TOP_K)

# Features
feats_tr_3w = label_candidate_features(compute_pairwise_features(cand_tr_3w, s1_tr_3w, s23), gt_tr_3w)
feats_tune_3w = label_candidate_features(compute_pairwise_features(cand_tune_3w, s1_tune_3w, s23), gt_tune_3w)
feats_test_3w = label_candidate_features(compute_pairwise_features(cand_test_3w, s1_test_3w, s23), gt_test_3w)

# Train on 60%
model_3w = train_lightgbm_model(feats_tr_3w, feats_tune_3w)

# Select threshold on 20% Thresh-Tune split
best_thresh_3w, tune_score_3w, tune_metrics_3w = optimize_macro_f05_threshold(
    model_3w, feats_tune_3w, gt_tune_3w, tune_ids_3w
)

# Apply FROZEN threshold to UNTOUCHED 20% test split
X_test_3w = feats_test_3w.select(FEATURE_COLUMNS).to_numpy()
test_probs_3w = model_3w.predict_proba(X_test_3w)[:, 1]
scored_test_3w = feats_test_3w.select(["source1_entity_id", "candidate_entity_id"]).with_columns(pl.Series("prob", test_probs_3w))

passed_test_3w = scored_test_3w.filter(pl.col("prob") >= best_thresh_3w)
grouped_test_3w = passed_test_3w.group_by("source1_entity_id").agg(pl.col("candidate_entity_id").unique().alias("preds"))
preds_map_test_3w = {r["source1_entity_id"]: ",".join(r["preds"]) for r in grouped_test_3w.iter_rows(named=True)}

# Evaluate on untouched test split with independent evaluator
gt_test_tmp = "temp_gt_test_3w.tsv"
pred_test_tmp = "temp_pred_test_3w.tsv"
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": ",".join(gt_test_3w.get(s, set()))} for s in sorted(list(test_ids_3w))]).write_csv(gt_test_tmp, separator="\t", quote_style="never")
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": preds_map_test_3w.get(s, "")} for s in sorted(list(test_ids_3w))]).write_csv(pred_test_tmp, separator="\t", quote_style="never")

untouched_eval = evaluate_entity_resolution_independent(gt_test_tmp, pred_test_tmp)
Path(gt_test_tmp).unlink(missing_ok=True)
Path(pred_test_tmp).unlink(missing_ok=True)

part7_summary = {
    "selected_threshold": float(best_thresh_3w),
    "threshold_selection_score": float(tune_score_3w),
    "final_untouched_validation_score": float(untouched_eval["macro_f05"]),
    "untouched_precision": float(untouched_eval["macro_precision"]),
    "untouched_recall": float(untouched_eval["macro_recall"]),
    "untouched_singleton_acc": float(untouched_eval["singleton_accuracy"])
}

print(f"Threshold selected on Tune Split:        {best_thresh_3w:.4f}")
print(f"Threshold-selection score (Tune Split):  {tune_score_3w*100:.2f}%")
print(f"Final UNTOUCHED Validation Score:        {untouched_eval['macro_f05']*100:.2f}%")
print(f"  Untouched Precision:                  {untouched_eval['macro_precision']*100:.2f}%")
print(f"  Untouched Recall:                     {untouched_eval['macro_recall']*100:.2f}%")
print(f"  Untouched Singleton Accuracy:         {untouched_eval['singleton_accuracy']*100:.2f}%")

# ========================================================
# PART 8: BLOCKING K ABLATION (K = 25, 50, 100, 250, 500, 1000)
# ========================================================
print("\n=== PART 8: BLOCKING K ABLATION ===")
# Test blocking across K values on validation split of Seed 42
k_values = [25, 50, 100, 250, 500, 1000]
k_results = []

# Use seed 42 split from Part 6
np.random.seed(42)
shuffled = np.random.permutation(all_s1_sorted)
val_sz = int(len(shuffled) * 0.25)
val_ids_42 = set(shuffled[:val_sz])
tr_ids_42 = set(shuffled[val_sz:])
s1_tr_42 = s1.filter(pl.col("entity_id").is_in(tr_ids_42))
s1_val_42 = s1.filter(pl.col("entity_id").is_in(val_ids_42))
gt_val_42 = {k: v for k, v in gt_dict.items() if k in val_ids_42}

for k in k_values:
    t_start = time.perf_counter()
    cand_val_k = run_blocking(s1_val_42, s2, s3, top_k=k)
    t_elapsed = time.perf_counter() - t_start

    cand_counts = []
    val_cand_map_k = {}
    for r in cand_val_k.iter_rows(named=True):
        val_cand_map_k.setdefault(r["source1_entity_id"], set()).add(r["candidate_entity_id"])

    for s in val_ids_42:
        cand_counts.append(len(val_cand_map_k.get(s, set())))

    b_audit_k = compute_blocking_recall(val_cand_map_k, gt_val_42)
    
    k_entry = {
        "K": k,
        "blocking_recall": float(b_audit_k["blocking_recall"]),
        "avg_candidates": float(np.mean(cand_counts)),
        "median_candidates": float(np.median(cand_counts)),
        "p95_candidates": float(np.percentile(cand_counts, 95)),
        "max_candidates": int(np.max(cand_counts)),
        "runtime_s": float(t_elapsed)
    }
    print(f"K={k:4d} | Recall: {k_entry['blocking_recall']*100:.2f}% | Avg Cands: {k_entry['avg_candidates']:.1f} | Med: {k_entry['median_candidates']:.1f} | P95: {k_entry['p95_candidates']:.1f} | Max: {k_entry['max_candidates']} | Time: {k_entry['runtime_s']:.2f}s")
    k_results.append(k_entry)

# ========================================================
# PART 10: SINGLETON AUDIT
# ========================================================
print("\n=== PART 10: SINGLETON AUDIT ===")
# On Seed 42 validation split
singletons_val = [s for s, trues in gt_val_42.items() if len(trues) == 0]
non_singletons_val = [s for s, trues in gt_val_42.items() if len(trues) > 0]

# Check predictions from Seed 42 run
pred_map_42 = {s1: set(preds_map.get(s1, "").split(",")) if preds_map.get(s1, "") else set() for s1 in val_ids_42}

correct_sing = sum(1 for s in singletons_val if len(pred_map_42[s]) == 0)
incorrect_sing = len(singletons_val) - correct_sing
sing_acc = (correct_sing / len(singletons_val)) if singletons_val else 1.0

# Singleton contribution to score
# Score = (sing_acc * n_sing + non_sing_score * n_non_sing) / n_total
total_val = len(val_ids_42)
singleton_contribution = (correct_sing * 1.0) / total_val

part10_summary = {
    "total_singletons_val": len(singletons_val),
    "correct_singletons": correct_sing,
    "incorrect_singletons": incorrect_sing,
    "singleton_accuracy": float(sing_acc),
    "singleton_share_of_val_set_pct": float((len(singletons_val) / total_val) * 100),
    "direct_score_contribution_pts": float(singleton_contribution * 100)
}

print(f"Total Validation Singletons:     {len(singletons_val)} ({part10_summary['singleton_share_of_val_set_pct']:.2f}% of val set)")
print(f"Correct Singleton Predictions:   {correct_sing}")
print(f"Incorrect Singleton Predictions: {incorrect_sing}")
print(f"Singleton Accuracy:              {sing_acc*100:.2f}%")
print(f"Direct Score Contribution:       {singleton_contribution*100:.2f} percentage points of final Macro F0.5")

# Save all results to audit_parts_6_7_8_10_results.json
full_audit_data = {
    "part6_multi_seed": part6_summary,
    "part7_threshold_audit": part7_summary,
    "part8_blocking_k_ablation": k_results,
    "part10_singleton_audit": part10_summary
}

with open(str(Path(__file__).resolve().parent / "results" / "audit_parts_6_7_8_10_results.json"), "w", encoding="utf-8") as f:
    json.dump(full_audit_data, f, indent=2)

print("\n[+] Audit Parts 6, 7, 8, 10 completed and saved to audit_parts_6_7_8_10_results.json")
