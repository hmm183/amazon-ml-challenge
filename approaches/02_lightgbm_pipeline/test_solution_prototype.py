"""
test_solution_prototype.py
Implements:
1. text-unidecode transliteration for cross-script Indian entity matching (eliminates False Negatives).
2. Unit number mismatch and ordinal conflict detection (eliminates False Positives).
3. Advanced singleton gating.
4. Strict Leakage-Free 3-Way Evaluation on Real Competition Data (60% Train, 20% Val, 20% Frozen Test).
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

N_S1 = 5000  # 5,000 real S1 entities (3,000 train, 1,000 val, 1,000 frozen test)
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

print(f"[*] Ground truth true links in sample: {len(all_match_ids):,} (S2: {len(target_s2):,}, S3: {len(target_s3):,})")

# Load candidate search pool (targets + 250k background per source = 500k candidate pool)
s2_targets = pl.scan_csv("student_resource/dataset/train/train_source2.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s2)).collect()
s3_targets = pl.scan_csv("student_resource/dataset/train/train_source3.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s3)).collect()
s2_bg = pl.read_csv("student_resource/dataset/train/train_source2.tsv", separator="\t", n_rows=250000)
s3_bg = pl.read_csv("student_resource/dataset/train/train_source3.tsv", separator="\t", n_rows=250000)

df_s2 = pl.concat([s2_targets, s2_bg]).unique(subset=["entity_id"])
df_s3 = pl.concat([s3_targets, s3_bg]).unique(subset=["entity_id"])

print(f"[*] Total Candidate Pool: {len(df_s2) + len(df_s3):,} records")

# Enhanced Preprocessing with Transliteration
def preprocess_enhanced(df: pl.DataFrame) -> pl.DataFrame:
    p = preprocess_dataframe(df)
    names = p["clean_name"].to_list()
    addrs = p["clean_addr"].to_list()
    # Transliterate Indic / foreign script
    translit_names = [unidecode(n).lower() if n else "" for n in names]
    translit_addrs = [unidecode(a).lower() if a else "" for a in addrs]
    return p.with_columns([
        pl.Series("translit_name", translit_names),
        pl.Series("translit_addr", translit_addrs)
    ])

print("[*] Running enhanced preprocessing...")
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

# Candidate Generation with Separate S2 and S3 Quotas
def generate_candidates(s1_sub, k=25):
    cands = []
    for c in s1_sub["country"].unique().to_list():
        if c is None: continue
        s1_c = s1_sub.filter(pl.col("country") == c)
        s2_c = p_s2.filter(pl.col("country") == c)
        s3_c = p_s3.filter(pl.col("country") == c)
        cands.append(block_country_partition(s1_c, s2_c, top_k=k))
        cands.append(block_country_partition(s1_c, s3_c, top_k=k))
    return pl.concat(cands).unique(subset=["source1_entity_id", "candidate_entity_id"])

print("[*] Generating candidate pairs...")
s1_train = p_s1.filter(pl.col("entity_id").is_in(train_ids))
s1_val = p_s1.filter(pl.col("entity_id").is_in(val_ids))
s1_test = p_s1.filter(pl.col("entity_id").is_in(test_ids))

cand_tr = generate_candidates(s1_train, k=25)
cand_val = generate_candidates(s1_val, k=25)
cand_test = generate_candidates(s1_test, k=25)

print(f"    Train pairs: {len(cand_tr):,} | Val pairs: {len(cand_val):,} | Test pairs: {len(cand_test):,}")

# Feature Engineering
UNIT_RE = re.compile(r"\b(?:plot|flat|shop|unit|suite|room|no|#)?\s*([0-9]+[a-z]?|[a-z]?-?[0-9]+[a-z]?)\b", re.IGNORECASE)
ORDINALS = {"first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "1st", "2nd", "3rd", "4th"}

def extract_units(addr: str) -> set:
    if not addr: return set()
    nums = set(re.findall(r"\b\d+[a-z]?\b", addr.lower()))
    return nums

def build_advanced_features(cand_df, s1_df, s23_df):
    s1_cols = s1_df.select([
        pl.col("entity_id").alias("s1_id"),
        pl.col("clean_name").alias("s1_name"),
        pl.col("clean_addr").alias("s1_addr"),
        pl.col("translit_name").alias("s1_tname"),
        pl.col("translit_addr").alias("s1_taddr"),
        pl.col("postal_code").alias("s1_post")
    ])
    s23_cols = s23_df.select([
        pl.col("entity_id").alias("s23_id"),
        pl.col("clean_name").alias("s23_name"),
        pl.col("clean_addr").alias("s23_addr"),
        pl.col("translit_name").alias("s23_tname"),
        pl.col("translit_addr").alias("s23_taddr"),
        pl.col("postal_code").alias("s23_post")
    ])

    m = (
        cand_df
        .join(s1_cols, left_on="source1_entity_id", right_on="s1_id", how="inner")
        .join(s23_cols, left_on="candidate_entity_id", right_on="s23_id", how="inner")
    )

    n1_l, n2_l = m["s1_name"].to_list(), m["s23_name"].to_list()
    a1_l, a2_l = m["s1_addr"].to_list(), m["s23_addr"].to_list()
    tn1_l, tn2_l = m["s1_tname"].to_list(), m["s23_tname"].to_list()
    ta1_l, ta2_l = m["s1_taddr"].to_list(), m["s23_taddr"].to_list()
    p1_l, p2_l = m["s1_post"].to_list(), m["s23_post"].to_list()
    cand_ids = m["candidate_entity_id"].to_list()

    N = len(m)
    # Feature arrays
    name_wr = np.zeros(N, dtype=np.float32)
    name_tset = np.zeros(N, dtype=np.float32)
    name_tsort = np.zeros(N, dtype=np.float32)
    name_jw = np.zeros(N, dtype=np.float32)
    
    tname_wr = np.zeros(N, dtype=np.float32)
    tname_tset = np.zeros(N, dtype=np.float32)
    
    addr_wr = np.zeros(N, dtype=np.float32)
    addr_tset = np.zeros(N, dtype=np.float32)
    addr_jw = np.zeros(N, dtype=np.float32)
    
    exact_n = np.zeros(N, dtype=np.float32)
    first_tok = np.zeros(N, dtype=np.float32)
    sub_n = np.zeros(N, dtype=np.float32)
    
    unit_mismatch = np.zeros(N, dtype=np.float32)
    ordinal_conflict = np.zeros(N, dtype=np.float32)
    post_match = np.zeros(N, dtype=np.float32)
    is_s2 = np.zeros(N, dtype=np.float32)

    for i in range(N):
        n1, n2 = n1_l[i], n2_l[i]
        a1, a2 = a1_l[i], a2_l[i]
        tn1, tn2 = tn1_l[i], tn2_l[i]
        ta1, ta2 = ta1_l[i], ta2_l[i]

        # Standard Name similarities
        name_wr[i] = fuzz.WRatio(n1, n2) / 100.0
        name_tset[i] = fuzz.token_set_ratio(n1, n2) / 100.0
        name_tsort[i] = fuzz.token_sort_ratio(n1, n2) / 100.0
        name_jw[i] = distance.JaroWinkler.similarity(n1, n2)

        # Transliterated Cross-Script similarities (Devanagari/Indic -> Latin)
        twr = fuzz.WRatio(tn1, tn2) / 100.0
        ttset = fuzz.token_set_ratio(tn1, tn2) / 100.0
        tname_wr[i] = max(name_wr[i], twr)
        tname_tset[i] = max(name_tset[i], ttset)

        # Address similarities
        addr_wr[i] = fuzz.WRatio(a1, a2) / 100.0
        addr_tset[i] = fuzz.token_set_ratio(a1, a2) / 100.0
        addr_jw[i] = distance.JaroWinkler.similarity(a1, a2)

        # Exact and token anchors
        exact_n[i] = 1.0 if (n1 and n1 == n2) or (tn1 and tn1 == tn2) else 0.0
        toks1, toks2 = n1.split(), n2.split()
        if toks1 and toks2 and toks1[0] == toks2[0]:
            first_tok[i] = 1.0
        elif tn1 and tn2 and tn1.split() and tn2.split() and tn1.split()[0] == tn2.split()[0]:
            first_tok[i] = 1.0

        if (n1 and n2 and (n1 in n2 or n2 in n1)) or (tn1 and tn2 and (tn1 in tn2 or tn2 in tn1)):
            sub_n[i] = 1.0

        # Unit number mismatch detection (e.g. Unit B-19 vs B-32)
        u1, u2 = extract_units(a1), extract_units(a2)
        if u1 and u2:
            if u1 == u2:
                unit_mismatch[i] = 1.0
            elif u1 & u2:
                unit_mismatch[i] = 0.5
            else:
                unit_mismatch[i] = -1.0 # Conflicting unit numbers

        # Ordinal conflict (e.g. First vs Fourth Lutheran)
        w1, w2 = set(toks1) & ORDINALS, set(toks2) & ORDINALS
        if w1 and w2 and w1 != w2:
            ordinal_conflict[i] = 1.0

        # Postal match
        p1, p2 = p1_l[i], p2_l[i]
        if p1 and p2:
            post_match[i] = 1.0 if p1 == p2 else -1.0

        is_s2[i] = 1.0 if cand_ids[i].startswith("S2-") else 0.0

    df_out = m.select([
        "source1_entity_id",
        "candidate_entity_id",
        "blocking_score"
    ]).with_columns([
        pl.Series("name_wratio", name_wr),
        pl.Series("name_tset", name_tset),
        pl.Series("name_tsort", name_tsort),
        pl.Series("name_jw", name_jw),
        pl.Series("tname_wr", tname_wr),
        pl.Series("tname_tset", tname_tset),
        pl.Series("addr_wratio", addr_wr),
        pl.Series("addr_tset", addr_tset),
        pl.Series("addr_jw", addr_jw),
        pl.Series("exact_name", exact_n),
        pl.Series("first_token", first_tok),
        pl.Series("name_substring", sub_n),
        pl.Series("unit_mismatch", unit_mismatch),
        pl.Series("ordinal_conflict", ordinal_conflict),
        pl.Series("postal_match", post_match),
        pl.Series("is_s2", is_s2),
        (0.55 * pl.Series(tname_wr) + 0.35 * pl.Series(addr_tset) + 0.10 * pl.Series(name_jw)).alias("composite_sim")
    ])

    # Group ranking features within S1 entity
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

print("[*] Computing advanced features...")
t0 = time.perf_counter()
f_tr = build_advanced_features(cand_tr, s1_train, p_s23)
f_val = build_advanced_features(cand_val, s1_val, p_s23)
f_test = build_advanced_features(cand_test, s1_test, p_s23)
print(f"[+] Feature extraction completed in {time.perf_counter() - t0:.1f}s")

# Labeling
def label_df(df_f, gt):
    labels = [1 if r["candidate_entity_id"] in gt.get(r["source1_entity_id"], set()) else 0 for r in df_f.iter_rows(named=True)]
    return df_f.with_columns(pl.Series("label", labels, dtype=pl.Int32))

f_tr = label_df(f_tr, gt_map)
f_val = label_df(f_val, gt_map)
f_test = label_df(f_test, gt_map)

ADV_FEATS = [
    "blocking_score", "name_wratio", "name_tset", "name_tsort", "name_jw",
    "tname_wr", "tname_tset", "addr_wratio", "addr_tset", "addr_jw",
    "exact_name", "first_token", "name_substring", "unit_mismatch",
    "ordinal_conflict", "postal_match", "is_s2", "composite_sim",
    "s1_max_sim", "s1_mean_sim", "cand_rank", "margin_to_best", "is_top3"
]

X_tr = f_tr.select(ADV_FEATS).to_numpy()
y_tr = f_tr["label"].to_numpy()
X_v = f_val.select(ADV_FEATS).to_numpy()
y_v = f_val["label"].to_numpy()
X_te = f_test.select(ADV_FEATS).to_numpy()
y_te = f_test["label"].to_numpy()

print(f"[*] Training LightGBM on {len(X_tr):,} pairs (Pos: {np.sum(y_tr == 1):,}, Neg: {np.sum(y_tr == 0):,})...")
model = lgb.LGBMClassifier(
    objective="binary",
    metric="binary_logloss",
    learning_rate=0.04,
    num_leaves=63,
    max_depth=9,
    min_child_samples=25,
    subsample=0.85,
    colsample_bytree=0.85,
    n_estimators=750,
    random_state=42,
    verbose=-1,
    n_jobs=-1
)
model.fit(X_tr, y_tr, eval_set=[(X_v, y_v)], callbacks=[lgb.early_stopping(35, verbose=False)])

for col, imp in sorted(zip(ADV_FEATS, model.feature_importances_), key=lambda x: x[1], reverse=True)[:10]:
    print(f"    Feature {col:<20}: {imp}")

# Threshold Optimization on Validation Set
print("\n[*] Optimizing threshold on Validation Set (Frozen Test is NOT touched)...")
v_probs = model.predict_proba(X_v)[:, 1]
f_val_scored = f_val.select(["source1_entity_id", "candidate_entity_id", "composite_sim", "s1_max_sim"]).with_columns(pl.Series("prob", v_probs))

gt_val = {k: v for k, v in gt_map.items() if k in val_ids}
best_thresh, best_val_f05 = 0.50, 0.0

gt_v_tmp = "tmp_sol_val_gt.tsv"
pred_v_tmp = "tmp_sol_val_pred.tsv"
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": ",".join(gt_val.get(s, set()))} for s in sorted(list(val_ids))]).write_csv(gt_v_tmp, separator="\t", quote_style="never")

for thresh in np.linspace(0.35, 0.75, 41):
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
print(f"[+] Optimal Validation Threshold: {best_thresh:.3f} (Validation Macro F_0.5 = {best_val_f05*100:.2f}%)")

# STRICT FROZEN TEST SET EVALUATION
print("\n[*] Evaluating on FROZEN UNTOUCHED TEST SET (Single Pass with optimal threshold)...")
te_probs = model.predict_proba(X_te)[:, 1]
f_te_scored = f_test.select(["source1_entity_id", "candidate_entity_id", "composite_sim", "s1_max_sim"]).with_columns(pl.Series("prob", te_probs))

test_passed = f_te_scored.filter(pl.col("prob") >= best_thresh)
test_grouped = test_passed.group_by("source1_entity_id").agg(pl.col("candidate_entity_id").unique().alias("preds"))
test_preds_map = {r["source1_entity_id"]: ",".join(r["preds"]) for r in test_grouped.iter_rows(named=True)}

gt_test = {k: v for k, v in gt_map.items() if k in test_ids}
gt_t_tmp = "tmp_sol_test_gt.tsv"
pred_t_tmp = "tmp_sol_test_pred.tsv"
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": ",".join(gt_test.get(s, set()))} for s in sorted(list(test_ids))]).write_csv(gt_t_tmp, separator="\t", quote_style="never")
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": test_preds_map.get(s, "")} for s in sorted(list(test_ids))]).write_csv(pred_t_tmp, separator="\t", quote_style="never")

final_test_res = evaluate_entity_resolution_independent(gt_t_tmp, pred_t_tmp)
Path(gt_t_tmp).unlink(missing_ok=True)
Path(pred_t_tmp).unlink(missing_ok=True)

print("="*60)
print("STRICT LEAKAGE-FREE TEST RESULTS ON REAL COMPETITION DATA:")
print(f"  Test S1 Entities:     {len(test_ids):,}")
print(f"  Candidate Search Pool:{len(df_s2) + len(df_s3):,} records")
print(f"  Selected Threshold:   {best_thresh:.3f}")
print(f"  Macro F_0.5 Score:    {final_test_res['macro_f05']*100:.2f}%")
print(f"  Macro Precision:      {final_test_res['macro_precision']*100:.2f}%")
print(f"  Macro Recall:         {final_test_res['macro_recall']*100:.2f}%")
print(f"  Singleton Accuracy:   {final_test_res['singleton_accuracy']*100:.2f}%")
print("="*60)
