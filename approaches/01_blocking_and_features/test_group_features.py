"""
test_group_features.py
Tests the impact of Learning-to-Rank / Group Features (margin to best, ratio to best, candidate rank,
s1 max similarity, Jaro-Winkler, number mismatch penalty) on REAL competition data.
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
from src.train import train_lightgbm_model
from independent_evaluator import evaluate_entity_resolution_independent
from rapidfuzz import fuzz, distance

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

p_s1 = preprocess_dataframe(s1_real)
p_s2 = preprocess_dataframe(df_s2)
p_s3 = preprocess_dataframe(df_s3)
p_s23 = pl.concat([p_s2, p_s3], how="vertical_relaxed")

# 75% Train (1500 entities), 25% Held-out Validation (500 entities)
np.random.seed(42)
shuffled_s1 = np.random.permutation(sorted(list(s1_ids)))
val_s1_ids = set(shuffled_s1[:500])
tr_s1_ids = set(shuffled_s1[500:])

s1_tr = p_s1.filter(pl.col("entity_id").is_in(tr_s1_ids))
s1_val = p_s1.filter(pl.col("entity_id").is_in(val_s1_ids))
gt_tr = {k: v for k, v in gt_map.items() if k in tr_s1_ids}
gt_val = {k: v for k, v in gt_map.items() if k in val_s1_ids}

# Blocking with K=35
print("[*] Running candidate blocking (K=35)...")
cand_tr = run_blocking(s1_tr, p_s2, p_s3, top_k=35)
cand_val = run_blocking(s1_val, p_s2, p_s3, top_k=35)

# Build advanced features
from src.features import compute_pairwise_features, extract_digit_set, jaccard_set

print("[*] Computing base features...")
feats_tr_base = compute_pairwise_features(cand_tr, s1_tr, p_s23)
feats_val_base = compute_pairwise_features(cand_val, s1_val, p_s23)

def add_advanced_and_group_features(df_feats: pl.DataFrame, df_s1: pl.DataFrame, df_s23: pl.DataFrame) -> pl.DataFrame:
    # 1. Jaro-Winkler distances & Number Mismatch
    s1_text = df_s1.select(["entity_id", "clean_name", "clean_addr"]).rename({"entity_id": "s1_id", "clean_name": "n1", "clean_addr": "a1"})
    s23_text = df_s23.select(["entity_id", "clean_name", "clean_addr"]).rename({"entity_id": "s23_id", "clean_name": "n2", "clean_addr": "a2"})
    
    joined = df_feats.join(s1_text, left_on="source1_entity_id", right_on="s1_id", how="left").join(s23_text, left_on="candidate_entity_id", right_on="s23_id", how="left")
    
    n1_l, n2_l = joined["n1"].to_list(), joined["n2"].to_list()
    a1_l, a2_l = joined["a1"].to_list(), joined["a2"].to_list()
    
    N = len(joined)
    name_jw = np.zeros(N, dtype=np.float32)
    addr_jw = np.zeros(N, dtype=np.float32)
    number_penalty = np.zeros(N, dtype=np.float32)
    
    for i in range(N):
        name_jw[i] = distance.JaroWinkler.similarity(n1_l[i], n2_l[i])
        addr_jw[i] = distance.JaroWinkler.similarity(a1_l[i], a2_l[i])
        
        d1 = extract_digit_set(a1_l[i])
        d2 = extract_digit_set(a2_l[i])
        if d1 and d2:
            # If both have street numbers/pin codes
            if d1 == d2:
                number_penalty[i] = 1.0
            elif d1 & d2:
                number_penalty[i] = 0.5
            else:
                number_penalty[i] = -1.0 # Distinct numbers on same street -> false positive penalty!
        else:
            number_penalty[i] = 0.0

    df_feats = df_feats.with_columns([
        pl.Series("name_jw", name_jw),
        pl.Series("addr_jw", addr_jw),
        pl.Series("number_penalty", number_penalty)
    ])
    
    # 2. Group / Learning-To-Rank Features within each S1 entity
    # Primary similarity signal
    sim_col = (0.50 * df_feats["composite_sim"] + 0.30 * df_feats["blocking_score"] + 0.20 * df_feats["name_jw"])
    df_feats = df_feats.with_columns(sim_col.alias("primary_sim"))
    
    # Group stats
    df_feats = df_feats.with_columns([
        pl.col("primary_sim").max().over("source1_entity_id").alias("s1_max_sim"),
        pl.col("primary_sim").mean().over("source1_entity_id").alias("s1_mean_sim"),
        pl.col("primary_sim").rank(descending=True).over("source1_entity_id").alias("cand_rank")
    ])
    
    df_feats = df_feats.with_columns([
        (pl.col("primary_sim") - pl.col("s1_max_sim")).alias("margin_to_best"),
        (pl.col("primary_sim") / (pl.col("s1_max_sim") + 1e-4)).alias("ratio_to_best"),
        # Singleton indicator: If highest match in group is poor, entity is very likely singleton
        (pl.col("s1_max_sim") < 0.40).cast(pl.Float32).alias("likely_singleton")
    ])
    
    return df_feats

print("[*] Adding group and margin features...")
feats_tr = add_advanced_and_group_features(feats_tr_base, s1_tr, p_s23)
feats_val = add_advanced_and_group_features(feats_val_base, s1_val, p_s23)

from src.train import label_candidate_features
feats_tr = label_candidate_features(feats_tr, gt_tr)
feats_val = label_candidate_features(feats_val, gt_val)

ADV_FEATURES = [
    "blocking_score", "name_wratio", "name_token_sort", "name_token_set",
    "addr_wratio", "addr_token_set", "name_jaccard", "addr_jaccard",
    "digit_overlap", "exact_name", "first_token_match", "postal_match",
    "name_len_diff", "name_substring", "common_tokens", "prefix_ratio",
    "addr_first_match", "composite_sim", "is_source2",
    # Advanced features
    "name_jw", "addr_jw", "number_penalty",
    "s1_max_sim", "cand_rank", "margin_to_best", "ratio_to_best", "likely_singleton"
]

import lightgbm as lgb
print(f"[*] Training Rank-Aware LightGBM on {len(feats_tr):,} pairs with {len(ADV_FEATURES)} features...")

X_tr = feats_tr.select(ADV_FEATURES).to_numpy()
y_tr = feats_tr["label"].to_numpy()
X_val = feats_val.select(ADV_FEATURES).to_numpy()
y_val = feats_val["label"].to_numpy()

model = lgb.LGBMClassifier(
    objective="binary",
    metric="binary_logloss",
    learning_rate=0.03,
    num_leaves=63,
    max_depth=9,
    min_child_samples=15,
    subsample=0.85,
    colsample_bytree=0.85,
    n_estimators=700,
    random_state=42,
    verbose=-1,
    n_jobs=-1
)

model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(30, verbose=False)])

for col, imp in sorted(zip(ADV_FEATURES, model.feature_importances_), key=lambda x: x[1], reverse=True)[:10]:
    print(f"  Feature {col:<20}: {imp}")

# Predict on validation
probs = model.predict_proba(X_val)[:, 1]
scored_val = feats_val.select(["source1_entity_id", "candidate_entity_id", "margin_to_best", "s1_max_sim"]).with_columns(pl.Series("prob", probs))

print("\n[*] Tuning threshold for Macro F_0.5 on held-out validation...")
best_score, best_t, best_p, best_r, best_s = 0, 0, 0, 0, 0

for thresh in np.linspace(0.20, 0.75, 56):
    # Rule: candidate must have prob >= thresh AND margin_to_best >= -0.25 AND s1_max_sim >= 0.40
    passed = scored_val.filter(
        (pl.col("prob") >= thresh) &
        (pl.col("margin_to_best") >= -0.22) &
        (pl.col("s1_max_sim") >= 0.38)
    )
    grouped = passed.group_by("source1_entity_id").agg(pl.col("candidate_entity_id").unique().alias("preds"))
    preds_map = {r["source1_entity_id"]: ",".join(r["preds"]) for r in grouped.iter_rows(named=True)}

    gt_tmp = "tmp_real_gt.tsv"
    pred_tmp = "tmp_real_pred.tsv"
    pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": ",".join(gt_val.get(s, set()))} for s in sorted(list(val_s1_ids))]).write_csv(gt_tmp, separator="\t", quote_style="never")
    pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": preds_map.get(s, "")} for s in sorted(list(val_s1_ids))]).write_csv(pred_tmp, separator="\t", quote_style="never")

    res = evaluate_entity_resolution_independent(gt_tmp, pred_tmp)
    Path(gt_tmp).unlink(missing_ok=True)
    Path(pred_tmp).unlink(missing_ok=True)

    if res["macro_f05"] > best_score:
        best_score = res["macro_f05"]
        best_t = thresh
        best_p = res["macro_precision"]
        best_r = res["macro_recall"]
        best_s = res["singleton_accuracy"]

print("="*60)
print("RANK-AWARE ADVANCED MODEL RESULTS ON REAL DATA:")
print(f"  Macro F_0.5:        {best_score*100:.2f}%")
print(f"  Macro Precision:    {best_p*100:.2f}%")
print(f"  Macro Recall:       {best_r*100:.2f}%")
print(f"  Singleton Accuracy: {best_s*100:.2f}%")
print(f"  Selected Threshold: {best_t:.3f}")
print("="*60)
