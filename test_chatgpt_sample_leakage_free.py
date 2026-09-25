"""
test_chatgpt_sample_leakage_free.py
Tests the enhanced model on student_resource/chatgpt_sample/ under strict 3-way leakage-free split:
60% Train (1200 S1) -> 20% Val (400 S1) -> 20% Frozen Test (400 S1).
"""
import sys
from pathlib import Path
import polars as pl
import numpy as np
import lightgbm as lgb

REPO_SRC = Path.cwd() / "code" / "business_entity_resolution"
sys.path.insert(0, str(REPO_SRC))

from src.preprocess import preprocess_dataframe
from src.blocking import run_blocking
from test_solution_prototype import preprocess_enhanced, build_advanced_features, label_df, ADV_FEATS
from independent_evaluator import evaluate_entity_resolution_independent

print("[*] Loading chatgpt_sample data...")
s1 = pl.read_csv("student_resource/chatgpt_sample/train/train_source1.tsv", separator="\t")
s2 = pl.read_csv("student_resource/chatgpt_sample/train/train_source2.tsv", separator="\t")
s3 = pl.read_csv("student_resource/chatgpt_sample/train/train_source3.tsv", separator="\t")
gt_df = pl.read_csv("student_resource/chatgpt_sample/train/train_ground_truth.tsv", separator="\t")

gt_map = {}
for r in gt_df.iter_rows(named=True):
    s1_id = r["source1_entity_id"]
    raw = r["matched_entity_ids"]
    if raw and str(raw).strip() and str(raw) != "null":
        gt_map[s1_id] = {x.strip() for x in str(raw).split(",") if x.strip()}
    else:
        gt_map[s1_id] = set()

for s in s1["entity_id"]:
    if s not in gt_map: gt_map[s] = set()

p_s1 = preprocess_enhanced(s1)
p_s2 = preprocess_enhanced(s2)
p_s3 = preprocess_enhanced(s3)
p_s23 = pl.concat([p_s2, p_s3], how="vertical_relaxed")

# Strict 3-Way Leakage-Free Split (60% Train, 20% Val, 20% Frozen Test)
np.random.seed(42)
all_ids = sorted(list(s1["entity_id"]))
shuffled = np.random.permutation(all_ids)
n = len(shuffled)
n_tr, n_v = int(0.60 * n), int(0.20 * n)

train_ids = set(shuffled[:n_tr])
val_ids = set(shuffled[n_tr:n_tr + n_v])
test_ids = set(shuffled[n_tr + n_v:])

print(f"[*] Split: {len(train_ids)} Train | {len(val_ids)} Val | {len(test_ids)} Frozen Test")

cand_all = run_blocking(p_s1, p_s2, p_s3, top_k=25)

s1_tr = p_s1.filter(pl.col("entity_id").is_in(train_ids))
s1_v = p_s1.filter(pl.col("entity_id").is_in(val_ids))
s1_te = p_s1.filter(pl.col("entity_id").is_in(test_ids))

c_tr = cand_all.filter(pl.col("source1_entity_id").is_in(train_ids))
c_v = cand_all.filter(pl.col("source1_entity_id").is_in(val_ids))
c_te = cand_all.filter(pl.col("source1_entity_id").is_in(test_ids))

f_tr = label_df(build_advanced_features(c_tr, s1_tr, p_s23), gt_map)
f_v = label_df(build_advanced_features(c_v, s1_v, p_s23), gt_map)
f_te = label_df(build_advanced_features(c_te, s1_te, p_s23), gt_map)

X_tr = f_tr.select(ADV_FEATS).to_numpy()
y_tr = f_tr["label"].to_numpy()
X_v = f_v.select(ADV_FEATS).to_numpy()
y_v = f_v["label"].to_numpy()
X_te = f_te.select(ADV_FEATS).to_numpy()
y_te = f_te["label"].to_numpy()

model = lgb.LGBMClassifier(
    objective="binary", metric="binary_logloss", learning_rate=0.035,
    num_leaves=63, max_depth=9, min_child_samples=15, subsample=0.85,
    colsample_bytree=0.85, n_estimators=600, random_state=42, verbose=-1, n_jobs=-1
)
model.fit(X_tr, y_tr, eval_set=[(X_v, y_v)], callbacks=[lgb.early_stopping(30, verbose=False)])

# Tune threshold on Val
v_probs = model.predict_proba(X_v)[:, 1]
f_v_scored = f_v.select(["source1_entity_id", "candidate_entity_id"]).with_columns(pl.Series("prob", v_probs))

gt_v_tmp = "tmp_chat_val_gt.tsv"
pred_v_tmp = "tmp_chat_val_pred.tsv"
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": ",".join(gt_map.get(s, set()))} for s in sorted(list(val_ids))]).write_csv(gt_v_tmp, separator="\t", quote_style="never")

best_t, best_score = 0.5, 0.0
for t in np.linspace(0.30, 0.75, 46):
    passed = f_v_scored.filter(pl.col("prob") >= t)
    grouped = passed.group_by("source1_entity_id").agg(pl.col("candidate_entity_id").unique().alias("preds"))
    preds_map = {r["source1_entity_id"]: ",".join(r["preds"]) for r in grouped.iter_rows(named=True)}
    pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": preds_map.get(s, "")} for s in sorted(list(val_ids))]).write_csv(pred_v_tmp, separator="\t", quote_style="never")
    res = evaluate_entity_resolution_independent(gt_v_tmp, pred_v_tmp)
    if res["macro_f05"] > best_score:
        best_score = res["macro_f05"]
        best_t = t

Path(gt_v_tmp).unlink(missing_ok=True)
Path(pred_v_tmp).unlink(missing_ok=True)
print(f"[+] Optimal Val Threshold: {best_t:.3f} (Val F0.5 = {best_score*100:.2f}%)")

# Frozen Test Evaluation
te_probs = model.predict_proba(X_te)[:, 1]
f_te_scored = f_te.select(["source1_entity_id", "candidate_entity_id"]).with_columns(pl.Series("prob", te_probs))
test_passed = f_te_scored.filter(pl.col("prob") >= best_t)
test_grouped = test_passed.group_by("source1_entity_id").agg(pl.col("candidate_entity_id").unique().alias("preds"))
test_preds_map = {r["source1_entity_id"]: ",".join(r["preds"]) for r in test_grouped.iter_rows(named=True)}

gt_t_tmp = "tmp_chat_te_gt.tsv"
pred_t_tmp = "tmp_chat_te_pred.tsv"
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": ",".join(gt_map.get(s, set()))} for s in sorted(list(test_ids))]).write_csv(gt_t_tmp, separator="\t", quote_style="never")
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": test_preds_map.get(s, "")} for s in sorted(list(test_ids))]).write_csv(pred_t_tmp, separator="\t", quote_style="never")

res_test = evaluate_entity_resolution_independent(gt_t_tmp, pred_t_tmp)
Path(gt_t_tmp).unlink(missing_ok=True)
Path(pred_t_tmp).unlink(missing_ok=True)

print("="*60)
print("STRICT LEAKAGE-FREE TEST SET RESULTS ON CHATGPT_SAMPLE:")
print(f"  Macro F_0.5 Score:    {res_test['macro_f05']*100:.2f}%")
print(f"  Macro Precision:      {res_test['macro_precision']*100:.2f}%")
print(f"  Macro Recall:         {res_test['macro_recall']*100:.2f}%")
print(f"  Singleton Accuracy:   {res_test['singleton_accuracy']*100:.2f}%")
print("="*60)
