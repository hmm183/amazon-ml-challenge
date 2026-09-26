"""
experiment_scaling_and_tuning.py
Leakage-Free 3-Way Split Evaluation on Real Competition Data:
Train (60%) -> Validation (20%, early stop + threshold) -> Test (20%, frozen holdout).
"""
import sys
import time
import json
from pathlib import Path
import polars as pl
import numpy as np
import lightgbm as lgb
from rapidfuzz import fuzz, distance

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
from src.features import extract_digit_set, jaccard_set, common_prefix_len
from independent_evaluator import evaluate_entity_resolution_independent

N_S1 = 4000  # 4000 real S1 entities (2400 train, 800 val, 800 test)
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

print(f"[*] Found {len(all_match_ids)} true matches in Ground Truth (S2: {len(target_s2)}, S3: {len(target_s3)})")

# Load S2 and S3 candidate pool (target matches + 250k background each = 500k candidate pool)
s2_targets = pl.scan_csv("student_resource/dataset/train/train_source2.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s2)).collect()
s3_targets = pl.scan_csv("student_resource/dataset/train/train_source3.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s3)).collect()
s2_bg = pl.read_csv("student_resource/dataset/train/train_source2.tsv", separator="\t", n_rows=250000)
s3_bg = pl.read_csv("student_resource/dataset/train/train_source3.tsv", separator="\t", n_rows=250000)

df_s2 = pl.concat([s2_targets, s2_bg]).unique(subset=["entity_id"])
df_s3 = pl.concat([s3_targets, s3_bg]).unique(subset=["entity_id"])
df_s23 = pl.concat([df_s2, df_s3], how="vertical_relaxed")
print(f"[*] Total Candidate Search Pool: {len(df_s23):,} records (S2: {len(df_s2):,}, S3: {len(df_s3):,})")

# Preprocessing
p_s1 = preprocess_dataframe(s1_real)
p_s2 = preprocess_dataframe(df_s2)
p_s3 = preprocess_dataframe(df_s3)
p_s23 = pl.concat([p_s2, p_s3], how="vertical_relaxed")

# Strict 3-Way Leakage-Free Entity Split (60% Train, 20% Val, 20% Test)
np.random.seed(42)
all_ids_sorted = sorted(list(s1_ids))
shuffled = np.random.permutation(all_ids_sorted)
n_total = len(shuffled)
n_train = int(0.60 * n_total)
n_val = int(0.20 * n_total)

train_ids = set(shuffled[:n_train])
val_ids = set(shuffled[n_train:n_train + n_val])
test_ids = set(shuffled[n_train + n_val:])

print(f"[*] Leakage-Free Split: {len(train_ids)} Train | {len(val_ids)} Validation | {len(test_ids)} Frozen Test")

# Separate Blocking for S2 and S3 (Top-25 each = Top-50 total)
def generate_candidates_separated(df_s1_sub, df_s2_sub, df_s3_sub, k=25):
    countries = df_s1_sub["country"].unique().to_list()
    cands = []
    for c in countries:
        if c is None: continue
        s1_c = df_s1_sub.filter(pl.col("country") == c)
        s2_c = df_s2_sub.filter(pl.col("country") == c)
        s3_c = df_s3_sub.filter(pl.col("country") == c)
        
        c2 = block_country_partition(s1_c, s2_c, top_k=k)
        c3 = block_country_partition(s1_c, s3_c, top_k=k)
        cands.extend([c2, c3])
    return pl.concat(cands).unique(subset=["source1_entity_id", "candidate_entity_id"])

print("[*] Generating candidates via separated country-partitioned blocking (Top-25 S2 + Top-25 S3)...")
s1_train = p_s1.filter(pl.col("entity_id").is_in(train_ids))
s1_val = p_s1.filter(pl.col("entity_id").is_in(val_ids))
s1_test = p_s1.filter(pl.col("entity_id").is_in(test_ids))

cand_train = generate_candidates_separated(s1_train, p_s2, p_s3, k=25)
cand_val = generate_candidates_separated(s1_val, p_s2, p_s3, k=25)
cand_test = generate_candidates_separated(s1_test, p_s2, p_s3, k=25)

print(f"    Train Candidates: {len(cand_train):,}")
print(f"    Val Candidates:   {len(cand_val):,}")
print(f"    Test Candidates:  {len(cand_test):,}")

# Feature Engineering Function
def build_feature_table(cand_df, s1_df, s23_df):
    s1_cols = s1_df.select([
        pl.col("entity_id").alias("s1_id"),
        pl.col("clean_name").alias("s1_name"),
        pl.col("clean_addr").alias("s1_addr"),
        pl.col("first_token").alias("s1_first"),
        pl.col("postal_code").alias("s1_post")
    ])
    s23_cols = s23_df.select([
        pl.col("entity_id").alias("s23_id"),
        pl.col("clean_name").alias("s23_name"),
        pl.col("clean_addr").alias("s23_addr"),
        pl.col("first_token").alias("s23_first"),
        pl.col("postal_code").alias("s23_post")
    ])

    merged = (
        cand_df
        .join(s1_cols, left_on="source1_entity_id", right_on="s1_id", how="inner")
        .join(s23_cols, left_on="candidate_entity_id", right_on="s23_id", how="inner")
    )

    n1_l, n2_l = merged["s1_name"].to_list(), merged["s23_name"].to_list()
    a1_l, a2_l = merged["s1_addr"].to_list(), merged["s23_addr"].to_list()
    f1_l, f2_l = merged["s1_first"].to_list(), merged["s23_first"].to_list()
    p1_l, p2_l = merged["s1_post"].to_list(), merged["s23_post"].to_list()
    c_ids = merged["candidate_entity_id"].to_list()

    N = len(merged)
    name_wr = np.zeros(N, dtype=np.float32)
    name_ts = np.zeros(N, dtype=np.float32)
    name_tset = np.zeros(N, dtype=np.float32)
    name_jw = np.zeros(N, dtype=np.float32)
    name_jacc = np.zeros(N, dtype=np.float32)
    exact_n = np.zeros(N, dtype=np.float32)
    first_tok = np.zeros(N, dtype=np.float32)
    name_sub = np.zeros(N, dtype=np.float32)
    prefix_r = np.zeros(N, dtype=np.float32)
    name_ldiff = np.zeros(N, dtype=np.float32)

    addr_wr = np.zeros(N, dtype=np.float32)
    addr_tset = np.zeros(N, dtype=np.float32)
    addr_jw = np.zeros(N, dtype=np.float32)
    addr_jacc = np.zeros(N, dtype=np.float32)
    digit_ov = np.zeros(N, dtype=np.float32)
    num_pen = np.zeros(N, dtype=np.float32)
    post_m = np.zeros(N, dtype=np.float32)
    is_s2 = np.zeros(N, dtype=np.float32)

    for i in range(N):
        n1, n2 = n1_l[i], n2_l[i]
        a1, a2 = a1_l[i], a2_l[i]

        name_wr[i] = fuzz.WRatio(n1, n2) / 100.0
        name_ts[i] = fuzz.token_sort_ratio(n1, n2) / 100.0
        name_tset[i] = fuzz.token_set_ratio(n1, n2) / 100.0
        name_jw[i] = distance.JaroWinkler.similarity(n1, n2)

        t1, t2 = set(n1.split()), set(n2.split())
        inter = len(t1 & t2)
        name_jacc[i] = inter / len(t1 | t2) if (t1 or t2) else 0.0

        exact_n[i] = 1.0 if (n1 == n2 and len(n1) > 0) else 0.0
        first_tok[i] = 1.0 if (f1_l[i] and f1_l[i] == f2_l[i]) else 0.0
        if n1 and n2 and (n1 in n2 or n2 in n1):
            name_sub[i] = 1.0
        min_l = min(len(n1), len(n2))
        prefix_r[i] = common_prefix_len(n1, n2) / min_l if min_l > 0 else 0.0
        max_l = max(len(n1), len(n2))
        name_ldiff[i] = abs(len(n1) - len(n2)) / max_l if max_l > 0 else 0.0

        addr_wr[i] = fuzz.WRatio(a1, a2) / 100.0
        addr_tset[i] = fuzz.token_set_ratio(a1, a2) / 100.0
        addr_jw[i] = distance.JaroWinkler.similarity(a1, a2)

        at1, at2 = set(a1.split()), set(a2.split())
        addr_jacc[i] = jaccard_set(at1, at2)

        d1, d2 = extract_digit_set(a1), extract_digit_set(a2)
        digit_ov[i] = jaccard_set(d1, d2)
        if d1 and d2:
            num_pen[i] = 1.0 if d1 == d2 else (-1.0 if not (d1 & d2) else 0.0)

        p1, p2 = p1_l[i], p2_l[i]
        post_m[i] = 1.0 if (p1 and p2 and p1 == p2) else (-1.0 if (p1 and p2 and p1 != p2) else 0.0)
        is_s2[i] = 1.0 if c_ids[i].startswith("S2-") else 0.0

    df_out = merged.select([
        "source1_entity_id",
        "candidate_entity_id",
        "blocking_score"
    ]).with_columns([
        pl.Series("name_wratio", name_wr),
        pl.Series("name_token_sort", name_ts),
        pl.Series("name_token_set", name_tset),
        pl.Series("name_jw", name_jw),
        pl.Series("name_jaccard", name_jaccacc := name_jacc),
        pl.Series("exact_name", exact_n),
        pl.Series("first_token_match", first_tok),
        pl.Series("name_substring", name_sub),
        pl.Series("prefix_ratio", prefix_r),
        pl.Series("name_len_diff", name_ldiff),
        pl.Series("addr_wratio", addr_wr),
        pl.Series("addr_token_set", addr_tset),
        pl.Series("addr_jw", addr_jw),
        pl.Series("addr_jaccard", addr_jacc),
        pl.Series("digit_overlap", digit_ov),
        pl.Series("number_penalty", num_pen),
        pl.Series("postal_match", post_m),
        pl.Series("is_source2", is_s2),
        (0.50 * pl.Series(name_ts) + 0.35 * pl.Series(addr_tset) + 0.15 * pl.Series(name_jw)).alias("composite_sim")
    ])

    # Within-group ranking features (per S1 entity)
    df_out = df_out.with_columns([
        pl.col("composite_sim").max().over("source1_entity_id").alias("s1_max_sim"),
        pl.col("composite_sim").mean().over("source1_entity_id").alias("s1_mean_sim"),
        pl.col("composite_sim").rank(descending=True).over("source1_entity_id").alias("cand_rank")
    ])
    df_out = df_out.with_columns([
        (pl.col("composite_sim") - pl.col("s1_max_sim")).alias("margin_to_best"),
        (pl.col("cand_rank") <= 3).cast(pl.Float32).alias("is_top3")
    ])
    return df_out

print("[*] Computing pairwise and group features...")
t_f0 = time.perf_counter()
f_train = build_feature_table(cand_train, s1_train, p_s23)
f_val = build_feature_table(cand_val, s1_val, p_s23)
f_test = build_feature_table(cand_test, s1_test, p_s23)
print(f"[+] Feature computation finished in {time.perf_counter() - t_f0:.1f}s")

# Labeling
def add_labels(df_f, gt):
    labels = [1 if r["candidate_entity_id"] in gt.get(r["source1_entity_id"], set()) else 0 for r in df_f.iter_rows(named=True)]
    return df_f.with_columns(pl.Series("label", labels, dtype=pl.Int32))

f_train = add_labels(f_train, gt_map)
f_val = add_labels(f_val, gt_map)
f_test = add_labels(f_test, gt_map)

FEATURES = [
    "blocking_score", "name_wratio", "name_token_sort", "name_token_set", "name_jw",
    "name_jaccard", "exact_name", "first_token_match", "name_substring", "prefix_ratio",
    "name_len_diff", "addr_wratio", "addr_token_set", "addr_jw", "addr_jaccard",
    "digit_overlap", "number_penalty", "postal_match", "is_source2", "composite_sim",
    "s1_max_sim", "s1_mean_sim", "cand_rank", "margin_to_best", "is_top3"
]

X_tr = f_train.select(FEATURES).to_numpy()
y_tr = f_train["label"].to_numpy()
X_val = f_val.select(FEATURES).to_numpy()
y_val = f_val["label"].to_numpy()
X_te = f_test.select(FEATURES).to_numpy()
y_te = f_test["label"].to_numpy()

print(f"[*] Training LightGBM on {len(X_tr):,} pairs (Pos: {np.sum(y_tr == 1):,}, Neg: {np.sum(y_tr == 0):,})...")
model = lgb.LGBMClassifier(
    objective="binary",
    metric="binary_logloss",
    learning_rate=0.04,
    num_leaves=63,
    max_depth=9,
    min_child_samples=20,
    subsample=0.85,
    colsample_bytree=0.85,
    n_estimators=800,
    random_state=42,
    verbose=-1,
    n_jobs=-1
)

model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(35, verbose=False)])

for col, imp in sorted(zip(FEATURES, model.feature_importances_), key=lambda x: x[1], reverse=True)[:10]:
    print(f"    Feature {col:<20}: {imp}")

# Predict on Validation to tune threshold
val_probs = model.predict_proba(X_val)[:, 1]
f_val_scored = f_val.select(["source1_entity_id", "candidate_entity_id"]).with_columns(pl.Series("prob", val_probs))

print("\n[*] Optimizing threshold on Validation Set (NEVER looking at Test)...")
gt_val = {k: v for k, v in gt_map.items() if k in val_ids}
best_thresh, best_val_f05 = 0.50, 0.0

gt_v_tmp = "tmp_exp_val_gt.tsv"
pred_v_tmp = "tmp_exp_val_pred.tsv"
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": ",".join(gt_val.get(s, set()))} for s in sorted(list(val_ids))]).write_csv(gt_v_tmp, separator="\t", quote_style="never")

for thresh in np.linspace(0.30, 0.75, 46):
    passed = f_val_scored.filter(pl.col("prob") >= thresh)
    grouped = passed.group_by("source1_entity_id").agg(pl.col("candidate_entity_id").unique().alias("preds"))
    preds_map = {r["source1_entity_id"]: ",".join(r["preds"]) for r in grouped.iter_rows(named=True)}
    pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": preds_map.get(s, "")} for s in sorted(list(val_ids))]).write_csv(pred_v_tmp, separator="\t", quote_style="never")
    res = evaluate_entity_resolution_independent(gt_v_tmp, pred_v_tmp)
    if res["macro_f05"] > best_val_f05:
        best_val_f05 = res["macro_f05"]
        best_thresh = thresh

Path(gt_v_tmp).unlink(missing_ok=True)
Path(pred_v_tmp).unlink(missing_ok=True)
print(f"[+] Optimal Validation Threshold: {best_thresh:.3f} (Val Macro F_0.5 = {best_val_f05*100:.2f}%)")

# STRICT FROZEN TEST EVALUATION
print("\n[*] Evaluating on FROZEN UNTOUCHED TEST SET (Single Pass with optimal threshold)...")
test_probs = model.predict_proba(X_te)[:, 1]
f_test_scored = f_test.select(["source1_entity_id", "candidate_entity_id"]).with_columns(pl.Series("prob", test_probs))
test_passed = f_test_scored.filter(pl.col("prob") >= best_thresh)
test_grouped = test_passed.group_by("source1_entity_id").agg(pl.col("candidate_entity_id").unique().alias("preds"))
test_preds_map = {r["source1_entity_id"]: ",".join(r["preds"]) for r in test_grouped.iter_rows(named=True)}

gt_test = {k: v for k, v in gt_map.items() if k in test_ids}
gt_t_tmp = "tmp_exp_test_gt.tsv"
pred_t_tmp = "tmp_exp_test_pred.tsv"
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": ",".join(gt_test.get(s, set()))} for s in sorted(list(test_ids))]).write_csv(gt_t_tmp, separator="\t", quote_style="never")
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": test_preds_map.get(s, "")} for s in sorted(list(test_ids))]).write_csv(pred_t_tmp, separator="\t", quote_style="never")

final_test_res = evaluate_entity_resolution_independent(gt_t_tmp, pred_t_tmp)
Path(gt_t_tmp).unlink(missing_ok=True)
Path(pred_t_tmp).unlink(missing_ok=True)

print("="*60)
print("STRICT LEAKAGE-FREE TEST RESULTS ON REAL COMPETITION DATA:")
print(f"  Test S1 Entities:     {len(test_ids):,}")
print(f"  Candidate Search Pool:{len(df_s23):,} records")
print(f"  Selected Threshold:   {best_thresh:.3f}")
print(f"  Macro F_0.5 Score:    {final_test_res['macro_f05']*100:.2f}%")
print(f"  Macro Precision:      {final_test_res['macro_precision']*100:.2f}%")
print(f"  Macro Recall:         {final_test_res['macro_recall']*100:.2f}%")
print(f"  Singleton Accuracy:   {final_test_res['singleton_accuracy']*100:.2f}%")
print("="*60)
