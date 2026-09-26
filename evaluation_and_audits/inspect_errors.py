"""
inspect_errors.py
Diagnose False Positives and False Negatives from experiment_scaling_and_tuning.py.
"""
import sys
from pathlib import Path
import polars as pl
import numpy as np
import lightgbm as lgb
from rapidfuzz import fuzz, distance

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

from src.preprocess import preprocess_dataframe
from src.blocking import block_country_partition
from src.features import extract_digit_set, jaccard_set, common_prefix_len

# Let's inspect 2000 S1 records with 500 test records
s1_real = pl.read_csv("student_resource/dataset/train/train_source1.tsv", separator="\t", n_rows=2000)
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
df_s23 = pl.concat([df_s2, df_s3], how="vertical_relaxed")
p_s1 = preprocess_dataframe(s1_real)
p_s2 = preprocess_dataframe(df_s2)
p_s3 = preprocess_dataframe(df_s3)
p_s23 = pl.concat([p_s2, p_s3], how="vertical_relaxed")

all_ids_sorted = sorted(list(s1_ids))
np.random.seed(42)
shuffled = np.random.permutation(all_ids_sorted)
train_ids = set(shuffled[:1400])
test_ids = set(shuffled[1400:])

def get_cands(s1_sub, k=25):
    cands = []
    for c in s1_sub["country"].unique().to_list():
        if c is None: continue
        s1_c = s1_sub.filter(pl.col("country") == c)
        s2_c = p_s2.filter(pl.col("country") == c)
        s3_c = p_s3.filter(pl.col("country") == c)
        cands.append(block_country_partition(s1_c, s2_c, top_k=k))
        cands.append(block_country_partition(s1_c, s3_c, top_k=k))
    return pl.concat(cands).unique(subset=["source1_entity_id", "candidate_entity_id"])

s1_train = p_s1.filter(pl.col("entity_id").is_in(train_ids))
s1_test = p_s1.filter(pl.col("entity_id").is_in(test_ids))

cand_train = get_cands(s1_train, 25)
cand_test = get_cands(s1_test, 25)

# Fast feature table
from experiment_scaling_and_tuning import build_feature_table, add_labels, FEATURES

f_train = add_labels(build_feature_table(cand_train, s1_train, p_s23), gt_map)
f_test = add_labels(build_feature_table(cand_test, s1_test, p_s23), gt_map)

X_tr = f_train.select(FEATURES).to_numpy()
y_tr = f_train["label"].to_numpy()
X_te = f_test.select(FEATURES).to_numpy()
y_te = f_test["label"].to_numpy()

model = lgb.LGBMClassifier(
    objective="binary", metric="binary_logloss", learning_rate=0.04,
    num_leaves=63, max_depth=9, min_child_samples=20, subsample=0.85,
    colsample_bytree=0.85, n_estimators=600, random_state=42, verbose=-1, n_jobs=-1
)
model.fit(X_tr, y_tr)

probs = model.predict_proba(X_te)[:, 1]
f_test_scored = f_test.with_columns(pl.Series("prob", probs))

thresh = 0.60
fp = f_test_scored.filter((pl.col("prob") >= thresh) & (pl.col("label") == 0))
fn = f_test_scored.filter((pl.col("prob") < thresh) & (pl.col("label") == 1))

print(f"\n[*] Total Test Candidates: {len(f_test):,}")
print(f"[*] False Positives (prob >= {thresh}, label == 0): {len(fp):,}")
print(f"[*] False Negatives (prob < {thresh}, label == 1): {len(fn):,}")

# Join back raw text
s1_raw = {r["entity_id"]: r for r in s1_real.iter_rows(named=True)}
s23_raw = {r["entity_id"]: r for r in df_s23.iter_rows(named=True)}

def safe_str(val):
    if val is None: return "None"
    return str(val).encode('ascii', errors='replace').decode('ascii')

print("\n" + "="*50 + " TOP 5 FALSE POSITIVES " + "="*50)
for r in fp.sort("prob", descending=True).head(5).iter_rows(named=True):
    s1 = s1_raw.get(r["source1_entity_id"], {})
    c = s23_raw.get(r["candidate_entity_id"], {})
    print(f"\nProb: {r['prob']:.4f} | S1: {r['source1_entity_id']} vs Cand: {r['candidate_entity_id']}")
    print(f"  S1 Name:   {safe_str(s1.get('business_name'))}")
    print(f"  Cand Name: {safe_str(c.get('business_name'))}")
    print(f"  S1 Addr:   {safe_str(s1.get('business_address'))}")
    print(f"  Cand Addr: {safe_str(c.get('business_address'))}")
    print(f"  name_wratio: {r['name_wratio']:.2f} | addr_wratio: {r['addr_wratio']:.2f} | digit_overlap: {r['digit_overlap']:.2f} | postal_match: {r['postal_match']}")

print("\n" + "="*50 + " TOP 5 FALSE NEGATIVES " + "="*50)
for r in fn.sort("prob", descending=False).head(5).iter_rows(named=True):
    s1 = s1_raw.get(r["source1_entity_id"], {})
    c = s23_raw.get(r["candidate_entity_id"], {})
    print(f"\nProb: {r['prob']:.4f} | S1: {r['source1_entity_id']} vs Cand: {r['candidate_entity_id']}")
    print(f"  S1 Name:   {safe_str(s1.get('business_name'))}")
    print(f"  Cand Name: {safe_str(c.get('business_name'))}")
    print(f"  S1 Addr:   {safe_str(s1.get('business_address'))}")
    print(f"  Cand Addr: {safe_str(c.get('business_address'))}")
    print(f"  name_wratio: {r['name_wratio']:.2f} | addr_wratio: {r['addr_wratio']:.2f} | digit_overlap: {r['digit_overlap']:.2f} | postal_match: {r['postal_match']}")
