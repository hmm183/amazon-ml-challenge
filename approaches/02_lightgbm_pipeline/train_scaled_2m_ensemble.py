"""
train_scaled_2m_ensemble.py
Scaled 2-Million-Parameter 5-Fold Ensemble Pipeline for Amazon ML Challenge 2026.
Strict 3-Way Leakage-Free Protocol:
- 10,500 Train S1 Entities (5-Fold Cross-Validation, Out-of-Fold Threshold Optimization)
- 4,500 Frozen Holdout Test S1 Entities (Completely untouched, single-pass evaluation)
- Total Candidate Search Pool: 500,000+ real records
- Model Capacity: 5 folds x 1500 trees x 255 leaves ~ 1.91 Million parameters
"""
import sys
import time
import json
import re
from pathlib import Path
import polars as pl
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import KFold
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

N_S1 = 15000  # 15,000 real S1 entities (10,500 dev, 4,500 frozen test)
print(f"[*] Loading {N_S1:,} real S1 entities from train_source1.tsv...")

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

n_singletons = sum(1 for v in gt_map.values() if len(v) == 0)
print(f"[*] Found {len(all_match_ids):,} ground truth links (S2: {len(target_s2):,}, S3: {len(target_s3):,})")
print(f"[*] Singletons: {n_singletons:,} ({n_singletons / len(gt_map) * 100:.2f}%)")

# Load candidate search pool (targets + 250k background per source = 500k+ candidates)
print("[*] Loading candidate search pool from real S2 and S3...")
s2_targets = pl.scan_csv("student_resource/dataset/train/train_source2.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s2)).collect()
s3_targets = pl.scan_csv("student_resource/dataset/train/train_source3.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s3)).collect()
s2_bg = pl.read_csv("student_resource/dataset/train/train_source2.tsv", separator="\t", n_rows=250000)
s3_bg = pl.read_csv("student_resource/dataset/train/train_source3.tsv", separator="\t", n_rows=250000)

df_s2 = pl.concat([s2_targets, s2_bg]).unique(subset=["entity_id"])
df_s3 = pl.concat([s3_targets, s3_bg]).unique(subset=["entity_id"])
print(f"[*] Total Candidate Search Pool: {len(df_s2) + len(df_s3):,} records (S2: {len(df_s2):,}, S3: {len(df_s3):,})")

# Enhanced Preprocessing with Transliteration
def preprocess_enhanced(df: pl.DataFrame) -> pl.DataFrame:
    p = preprocess_dataframe(df)
    names = p["clean_name"].to_list()
    addrs = p["clean_addr"].to_list()
    translit_names = [unidecode(n).lower() if n else "" for n in names]
    translit_addrs = [unidecode(a).lower() if a else "" for a in addrs]
    return p.with_columns([
        pl.Series("translit_name", translit_names),
        pl.Series("translit_addr", translit_addrs)
    ])

print("[*] Running enhanced multi-lingual preprocessing...")
p_s1 = preprocess_enhanced(s1_real)
p_s2 = preprocess_enhanced(df_s2)
p_s3 = preprocess_enhanced(df_s3)
p_s23 = pl.concat([p_s2, p_s3], how="vertical_relaxed")

# Strict 3-Way Leakage-Free Entity Split (70% Dev = 10,500, 30% Frozen Test = 4,500)
np.random.seed(42)
all_ids_sorted = sorted(list(s1_ids))
shuffled = np.random.permutation(all_ids_sorted)
n_tot = len(shuffled)
n_dev = int(0.70 * n_tot)

dev_ids = set(shuffled[:n_dev])
test_ids = set(shuffled[n_dev:])

print(f"[*] Leakage-Free Split: {len(dev_ids):,} Dev Entities | {len(test_ids):,} Frozen Test Entities")

# Dual-Source Blocking (Top-35 S2 + Top-35 S3 = 70 candidates/entity)
def generate_candidates(s1_sub, k=35):
    cands = []
    for c in s1_sub["country"].unique().to_list():
        if c is None: continue
        s1_c = s1_sub.filter(pl.col("country") == c)
        s2_c = p_s2.filter(pl.col("country") == c)
        s3_c = p_s3.filter(pl.col("country") == c)
        cands.append(block_country_partition(s1_c, s2_c, top_k=k))
        cands.append(block_country_partition(s1_c, s3_c, top_k=k))
    return pl.concat(cands).unique(subset=["source1_entity_id", "candidate_entity_id"])

print("[*] Generating candidate pairs (Dual-Source K=35 per source)...")
s1_dev = p_s1.filter(pl.col("entity_id").is_in(dev_ids))
s1_test = p_s1.filter(pl.col("entity_id").is_in(test_ids))

cand_dev = generate_candidates(s1_dev, k=35)
cand_test = generate_candidates(s1_test, k=35)

print(f"    Dev candidate pairs:  {len(cand_dev):,}")
print(f"    Test candidate pairs: {len(cand_test):,}")

# Feature Engineering
COMMON_WORDS = {
    "group", "holdings", "trust", "enterprises", "services", "solutions",
    "associates", "industries", "international", "global", "national",
    "india", "bharat", "american", "usa", "us", "corp", "co", "ltd", "pvt", "llc", "inc", "private", "limited"
}

QUALIFIER_WORDS = {
    "motors", "tech", "technology", "technologies", "infra", "infrastructure",
    "agro", "agri", "foods", "hospitality", "pharma", "pharmaceuticals",
    "logistics", "retail", "chemicals", "textiles", "energy", "power",
    "finance", "capital", "ventures", "systems", "consulting", "software",
    "engineering", "metals", "minerals", "properties", "realty", "builders",
    "church", "school", "academy", "hospital", "clinic", "lab", "laboratories"
}

ORDINALS = {
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
    "1st", "2nd", "3rd", "4th", "5th", "one", "two", "three", "four"
}

UNIT_RE = re.compile(r"\b\d+[a-z]?\b", re.IGNORECASE)

def extract_units(addr: str):
    if not addr: return set()
    return set(UNIT_RE.findall(addr.lower()))

def extract_core_tokens(name: str):
    if not name: return set()
    return {w for w in re.findall(r"[a-z0-9]+", name.lower()) if w not in COMMON_WORDS}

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
    name_wr = np.zeros(N, dtype=np.float32)
    name_tset = np.zeros(N, dtype=np.float32)
    name_tsort = np.zeros(N, dtype=np.float32)
    name_jw = np.zeros(N, dtype=np.float32)
    
    tname_wr = np.zeros(N, dtype=np.float32)
    tname_tset = np.zeros(N, dtype=np.float32)
    
    addr_wr = np.zeros(N, dtype=np.float32)
    addr_tset = np.zeros(N, dtype=np.float32)
    addr_jw = np.zeros(N, dtype=np.float32)
    
    brand_exact = np.zeros(N, dtype=np.float32)
    extra_qualifier = np.zeros(N, dtype=np.float32)
    dist_jacc = np.zeros(N, dtype=np.float32)
    exact_name = np.zeros(N, dtype=np.float32)
    first_tok = np.zeros(N, dtype=np.float32)
    unit_mismatch = np.zeros(N, dtype=np.float32)
    post_match = np.zeros(N, dtype=np.float32)
    is_s2 = np.zeros(N, dtype=np.float32)
    token_diff_ratio = np.zeros(N, dtype=np.float32)

    for i in range(N):
        n1, n2 = n1_l[i], n2_l[i]
        a1, a2 = a1_l[i], a2_l[i]
        tn1, tn2 = tn1_l[i], tn2_l[i]

        name_wr[i] = fuzz.WRatio(n1, n2) / 100.0
        name_tset[i] = fuzz.token_set_ratio(n1, n2) / 100.0
        name_tsort[i] = fuzz.token_sort_ratio(n1, n2) / 100.0
        name_jw[i] = distance.JaroWinkler.similarity(n1, n2)

        twr = fuzz.WRatio(tn1, tn2) / 100.0
        ttset = fuzz.token_set_ratio(tn1, tn2) / 100.0
        tname_wr[i] = max(name_wr[i], twr)
        tname_tset[i] = max(name_tset[i], ttset)

        addr_wr[i] = fuzz.WRatio(a1, a2) / 100.0
        addr_tset[i] = fuzz.token_set_ratio(a1, a2) / 100.0
        addr_jw[i] = distance.JaroWinkler.similarity(a1, a2)

        core1 = extract_core_tokens(n1) or extract_core_tokens(tn1)
        core2 = extract_core_tokens(n2) or extract_core_tokens(tn2)
        if core1 and core2:
            if core1 == core2:
                brand_exact[i] = 1.0
            diff1 = core1 - core2
            diff2 = core2 - core1
            if (diff1 & QUALIFIER_WORDS) or (diff2 & QUALIFIER_WORDS):
                extra_qualifier[i] = -1.0
            elif (diff1 & ORDINALS) or (diff2 & ORDINALS):
                extra_qualifier[i] = -1.0
            inter = len(core1 & core2)
            union = len(core1 | core2)
            dist_jacc[i] = inter / union if union > 0 else 0.0

        exact_name[i] = 1.0 if (n1 and n1 == n2) or (tn1 and tn1 == tn2) else 0.0
        toks1, toks2 = n1.split(), n2.split()
        if toks1 and toks2:
            if toks1[0] == toks2[0]:
                first_tok[i] = 1.0
            # Token count diff ratio
            token_diff_ratio[i] = abs(len(toks1) - len(toks2)) / max(len(toks1), len(toks2))
        elif tn1 and tn2 and tn1.split() and tn2.split():
            if tn1.split()[0] == tn2.split()[0]:
                first_tok[i] = 1.0

        u1, u2 = extract_units(a1), extract_units(a2)
        if u1 and u2:
            if u1 == u2:
                unit_mismatch[i] = 1.0
            elif u1 & u2:
                unit_mismatch[i] = 0.5
            else:
                unit_mismatch[i] = -1.0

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
        pl.Series("brand_exact", brand_exact),
        pl.Series("extra_qualifier", extra_qualifier),
        pl.Series("dist_jacc", dist_jacc),
        pl.Series("exact_name", exact_name),
        pl.Series("first_tok", first_tok),
        pl.Series("unit_mismatch", unit_mismatch),
        pl.Series("post_match", post_match),
        pl.Series("is_s2", is_s2),
        pl.Series("token_diff_ratio", token_diff_ratio),
        (0.50 * pl.Series(tname_wr) + 0.35 * pl.Series(addr_tset) + 0.15 * pl.Series(dist_jacc)).alias("composite_sim")
    ])

    # Source-partitioned ranking and margins
    df_out = df_out.with_columns([
        pl.col("composite_sim").max().over(["source1_entity_id", "is_s2"]).alias("source_max_sim"),
        pl.col("composite_sim").max().over("source1_entity_id").alias("entity_max_sim"),
        pl.col("composite_sim").rank(descending=True).over(["source1_entity_id", "is_s2"]).alias("source_cand_rank")
    ])
    df_out = df_out.with_columns([
        (pl.col("composite_sim") - pl.col("source_max_sim")).alias("source_margin_to_best")
    ])
    return df_out

print("[*] Extracting 25+ features for Dev and Test candidate pairs...")
t0 = time.perf_counter()
f_dev = build_advanced_features(cand_dev, s1_dev, p_s23)
f_test = build_advanced_features(cand_test, s1_test, p_s23)
print(f"[+] Feature tables extracted in {time.perf_counter() - t0:.1f}s")

# Labeling
def label_df(df_f, gt):
    labels = [1 if r["candidate_entity_id"] in gt.get(r["source1_entity_id"], set()) else 0 for r in df_f.iter_rows(named=True)]
    return df_f.with_columns(pl.Series("label", labels, dtype=pl.Int32))

f_dev = label_df(f_dev, gt_map)
f_test = label_df(f_test, gt_map)

FEATURES = [
    "blocking_score", "name_wratio", "name_tset", "name_tsort", "name_jw",
    "tname_wr", "tname_tset", "addr_wratio", "addr_tset", "addr_jw",
    "brand_exact", "extra_qualifier", "dist_jacc", "exact_name", "first_tok",
    "unit_mismatch", "post_match", "is_s2", "token_diff_ratio", "composite_sim",
    "source_max_sim", "entity_max_sim", "source_cand_rank", "source_margin_to_best"
]

print(f"[*] Training Data: {len(f_dev):,} candidate pairs (True Links: {np.sum(f_dev['label'] == 1):,}, Negatives: {np.sum(f_dev['label'] == 0):,})")

# 5-Fold Stratified Group K-Fold Cross Validation
dev_entities = sorted(list(dev_ids))
kf = KFold(n_splits=5, shuffle=True, random_state=42)

models = []
oof_preds = np.zeros(len(f_dev), dtype=np.float32)

print("\n" + "="*70)
print(f"[*] Training 5-Fold LightGBM Ensemble (1,500 trees, 255 leaves ~ 1.91M parameters)")
print("="*70)

for fold, (train_idx, val_idx) in enumerate(kf.split(dev_entities)):
    fold_train_ents = set(dev_entities[i] for i in train_idx)
    fold_val_ents = set(dev_entities[i] for i in val_idx)

    # Boolean masks
    train_mask = f_dev["source1_entity_id"].is_in(fold_train_ents).to_numpy()
    val_mask = f_dev["source1_entity_id"].is_in(fold_val_ents).to_numpy()

    X_train = f_dev.filter(train_mask).select(FEATURES).to_numpy()
    y_train = f_dev.filter(train_mask)["label"].to_numpy()
    X_val = f_dev.filter(val_mask).select(FEATURES).to_numpy()
    y_val = f_dev.filter(val_mask)["label"].to_numpy()

    t_f = time.perf_counter()
    model = lgb.LGBMClassifier(
        objective="binary",
        metric="binary_logloss",
        learning_rate=0.03,
        num_leaves=255,
        max_depth=15,
        min_child_samples=30,
        subsample=0.80,
        colsample_bytree=0.80,
        n_estimators=1500,
        random_state=42 + fold * 10,
        verbose=-1,
        n_jobs=-1
    )

    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(45, verbose=False)])
    models.append(model)

    val_probs = model.predict_proba(X_val)[:, 1]
    oof_preds[val_mask] = val_probs

    print(f"  Fold {fold + 1}/5 trained in {time.perf_counter() - t_f:.1f}s | Trees: {model.best_iteration_} | Val LogLoss: {model.best_score_['valid_0']['binary_logloss']:.4f}")

# Total parameter count calculation
total_trees = sum(m.best_iteration_ for m in models)
total_leaves = sum(m.best_iteration_ * 255 for m in models)
print(f"\n[+] Total Ensemble Parameters: ~{total_leaves * 2:,} parameters across {total_trees:,} trees in 5 folds")

# Out-Of-Fold (OOF) Multi-Parameter Decision Boundary Optimization
print("\n[*] Optimizing Multi-Parameter Decision Boundary on Out-of-Fold Predictions...")
f_dev_scored = f_dev.select(["source1_entity_id", "candidate_entity_id", "is_s2"]).with_columns(pl.Series("prob", oof_preds))

f_dev_scored = f_dev_scored.with_columns([
    pl.col("prob").max().over("source1_entity_id").alias("entity_max_prob"),
    pl.col("prob").max().over(["source1_entity_id", "is_s2"]).alias("source_max_prob")
])
f_dev_scored = f_dev_scored.with_columns([
    (pl.col("prob") - pl.col("source_max_prob")).alias("margin_source")
])

gt_dev = {k: v for k, v in gt_map.items() if k in dev_ids}
gt_oof_tmp = "tmp_oof_gt.tsv"
pred_oof_tmp = "tmp_oof_pred.tsv"
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": ",".join(gt_dev.get(s, set()))} for s in sorted(list(dev_ids))]).write_csv(gt_oof_tmp, separator="\t", quote_style="never")

best_score = 0.0
best_params = {}

for base_t in [0.40, 0.45, 0.50, 0.55, 0.60]:
    for margin_d in [-0.25, -0.20, -0.15, -0.10, 0.0]:
        for s_gate in [0.45, 0.50, 0.55, 0.60, 0.65]:
            passed = f_dev_scored.filter(
                (pl.col("prob") >= base_t) &
                (pl.col("margin_source") >= margin_d) &
                (pl.col("entity_max_prob") >= s_gate)
            )
            grouped = passed.group_by("source1_entity_id").agg(pl.col("candidate_entity_id").unique().alias("preds"))
            preds_map = {r["source1_entity_id"]: ",".join(r["preds"]) for r in grouped.iter_rows(named=True)}
            pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": preds_map.get(s, "")} for s in sorted(list(dev_ids))]).write_csv(pred_oof_tmp, separator="\t", quote_style="never")
            res = evaluate_entity_resolution_independent(gt_oof_tmp, pred_oof_tmp)
            if res["macro_f05"] > best_score:
                best_score = res["macro_f05"]
                best_params = {
                    "base_thresh": base_t,
                    "margin_delta": margin_d,
                    "singleton_gate": s_gate,
                    "oof_f05": res["macro_f05"],
                    "oof_prec": res["macro_precision"],
                    "oof_rec": res["macro_recall"],
                    "oof_sing": res["singleton_accuracy"]
                }

Path(gt_oof_tmp).unlink(missing_ok=True)
Path(pred_oof_tmp).unlink(missing_ok=True)

print(f"[+] Optimal OOF Decision Boundary:")
print(f"    base_thresh:    {best_params['base_thresh']}")
print(f"    margin_delta:   {best_params['margin_delta']}")
print(f"    singleton_gate: {best_params['singleton_gate']}")
print(f"    OOF Macro F_0.5: {best_params['oof_f05']*100:.2f}% (P: {best_params['oof_prec']*100:.2f}%, R: {best_params['oof_rec']*100:.2f}%, Sing: {best_params['oof_sing']*100:.2f}%)")

# STRICT FROZEN TEST EVALUATION (5-FOLD ENSEMBLE AVERAGE)
print("\n" + "="*70)
print(f"[*] Evaluating on FROZEN UNTOUCHED TEST SET ({len(test_ids):,} entities from real competition data)...")
print("="*70)

X_test = f_test.select(FEATURES).to_numpy()
ensemble_test_probs = np.zeros(len(f_test), dtype=np.float32)

for fold, m in enumerate(models):
    ensemble_test_probs += m.predict_proba(X_test)[:, 1] / len(models)

f_test_scored = f_test.select(["source1_entity_id", "candidate_entity_id", "is_s2"]).with_columns(pl.Series("prob", ensemble_test_probs))
f_test_scored = f_test_scored.with_columns([
    pl.col("prob").max().over("source1_entity_id").alias("entity_max_prob"),
    pl.col("prob").max().over(["source1_entity_id", "is_s2"]).alias("source_max_prob")
])
f_test_scored = f_test_scored.with_columns([
    (pl.col("prob") - pl.col("source_max_prob")).alias("margin_source")
])

test_passed = f_test_scored.filter(
    (pl.col("prob") >= best_params["base_thresh"]) &
    (pl.col("margin_source") >= best_params["margin_delta"]) &
    (pl.col("entity_max_prob") >= best_params["singleton_gate"])
)
test_grouped = test_passed.group_by("source1_entity_id").agg(pl.col("candidate_entity_id").unique().alias("preds"))
test_preds_map = {r["source1_entity_id"]: ",".join(r["preds"]) for r in test_grouped.iter_rows(named=True)}

gt_test = {k: v for k, v in gt_map.items() if k in test_ids}
gt_final_tmp = "tmp_frozen_test_gt.tsv"
pred_final_tmp = "tmp_frozen_test_pred.tsv"
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": ",".join(gt_test.get(s, set()))} for s in sorted(list(test_ids))]).write_csv(gt_final_tmp, separator="\t", quote_style="never")
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": test_preds_map.get(s, "")} for s in sorted(list(test_ids))]).write_csv(pred_final_tmp, separator="\t", quote_style="never")

final_test_res = evaluate_entity_resolution_independent(gt_final_tmp, pred_final_tmp)
Path(gt_final_tmp).unlink(missing_ok=True)
Path(pred_final_tmp).unlink(missing_ok=True)

print("\n" + "="*70)
print("FINAL STRICT LEAKAGE-FREE TEST RESULTS ON REAL COMPETITION DATA:")
print(f"  Frozen Test S1 Entities: {len(test_ids):,}")
print(f"  Candidate Search Pool:   {len(df_s2) + len(df_s3):,} real records")
print(f"  Ensemble Parameters:     ~{total_leaves * 2:,} (5-fold x 255 leaves)")
print(f"  Macro F_0.5 Score:       {final_test_res['macro_f05']*100:.2f}%")
print(f"  Macro Precision:         {final_test_res['macro_precision']*100:.2f}%")
print(f"  Macro Recall:            {final_test_res['macro_recall']*100:.2f}%")
print(f"  Singleton Accuracy:      {final_test_res['singleton_accuracy']*100:.2f}%")
print("="*70)

# Save results
out_json = "scaled_2m_ensemble_results.json"
with open(out_json, "w", encoding="utf-8") as f:
    json.dump({
        "dev_s1_entities": len(dev_ids),
        "frozen_test_s1_entities": len(test_ids),
        "total_candidate_pool": len(df_s2) + len(df_s3),
        "total_parameters": total_leaves * 2,
        "n_trees_total": total_trees,
        "optimal_params": best_params,
        "test_results": final_test_res
    }, f, indent=2)

print(f"[+] Results saved to {out_json}")
