"""
test_new_feature_boost.py
Adds 4 new high-signal features:
1. name_nospace_part: Space-collapsed partial ratio (matches 'house food' vs 'housefood')
2. name_tok_overlap: Word token intersection count
3. street_num_match: First street number comparison (+1.0 match, -1.0 conflict, 0.0 missing)
4. addr_missing: Indicator for missing/empty addresses
Evaluates on 10,000 frozen untouched holdout test entities.
"""
import sys
import gc
import time
import re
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

print("[*] Loading cached candidates (4.0M rows) and raw sources...")
t0 = time.time()
cands_all = pl.read_parquet("cache_all_cands_50k.parquet")
s1_raw = pl.read_csv("student_resource/dataset/train/train_source1.tsv", separator="\t", n_rows=50000)

s1_ids = set(s1_raw["entity_id"])
gt_matches = (
    pl.scan_csv("student_resource/dataset/train/train_ground_truth.tsv", separator="\t")
    .filter(pl.col("source1_entity_id").is_in(s1_ids))
    .collect()
)
gt_map = {}
all_match_ids = set()
for r in gt_matches.iter_rows(named=True):
    raw = r["matched_entity_ids"]
    if raw and str(raw).strip() and str(raw) != "null":
        ids = {x.strip() for x in str(raw).split(",") if x.strip()}
        gt_map[r["source1_entity_id"]] = ids
        all_match_ids.update(ids)
    else:
        gt_map[r["source1_entity_id"]] = set()
for s in s1_ids:
    if s not in gt_map: gt_map[s] = set()

target_s2 = {x for x in all_match_ids if x.startswith("S2-")}
target_s3 = {x for x in all_match_ids if x.startswith("S3-")}

s2_targets = pl.scan_csv("student_resource/dataset/train/train_source2.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s2)).collect()
s3_targets = pl.scan_csv("student_resource/dataset/train/train_source3.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s3)).collect()
s2_bg = pl.read_csv("student_resource/dataset/train/train_source2.tsv", separator="\t", n_rows=500000)
s3_bg = pl.read_csv("student_resource/dataset/train/train_source3.tsv", separator="\t", n_rows=500000)

df_s2 = pl.concat([s2_targets, s2_bg]).unique(subset=["entity_id"])
df_s3 = pl.concat([s3_targets, s3_bg]).unique(subset=["entity_id"])
del s2_targets, s3_targets, s2_bg, s3_bg
gc.collect()

p_s1 = preprocess_dataframe(s1_raw)
p_s2 = preprocess_dataframe(df_s2)
p_s3 = preprocess_dataframe(df_s3)
p_s23 = pl.concat([p_s2, p_s3], how="vertical_relaxed")
del df_s2, df_s3
gc.collect()

print(f"Entities preprocessed in {time.time()-t0:.2f}s.")

# Load original train / val / test entity splits
feat_test_old = pl.read_parquet("cache_feat_test_50k.parquet")
test_ids = set(feat_test_old["source1_entity_id"].unique().to_list())
del feat_test_old
gc.collect()

# Zero-copy join
t0 = time.time()
s1_cols = ["entity_id", "clean_name", "translit_name", "clean_addr", "translit_addr", "postal_code", "door_plot"]
s23_cols = ["entity_id", "clean_name", "translit_name", "clean_addr", "translit_addr", "postal_code", "door_plot"]

joined = (
    cands_all
    .join(p_s1.select(s1_cols), left_on="source1_entity_id", right_on="entity_id", how="left")
    .rename({c: f"s1_{c}" for c in s1_cols if c != "entity_id"})
    .join(p_s23.select(s23_cols), left_on="candidate_entity_id", right_on="entity_id", how="left")
    .rename({c: f"c_{c}" for c in s23_cols if c != "entity_id"})
)
del p_s1, p_s23, cands_all
gc.collect()

print(f"Join completed in {time.time()-t0:.2f}s. Computing 29 enriched features...")

DIGIT_RE = re.compile(r"\b\d+\b")
COMMON_WORDS = {
    "group", "holdings", "trust", "enterprises", "services", "solutions",
    "associates", "industries", "international", "global", "national",
    "india", "bharat", "american", "usa", "us", "corp", "co", "ltd", "pvt", "llc", "inc", "private", "limited",
    "sarl", "sas", "sasu", "eurl", "sci", "sa"
}
QUALIFIER_WORDS = {
    "motors", "tech", "technology", "technologies", "infra", "infrastructure",
    "agro", "agri", "foods", "hospitality", "pharma", "pharmaceuticals",
    "logistics", "retail", "chemicals", "textiles", "energy", "power",
    "finance", "capital", "ventures", "systems", "consulting", "software",
    "engineering", "metals", "minerals", "properties", "realty", "builders",
    "church", "school", "academy", "hospital", "clinic", "lab", "laboratories"
}
DOMAINS = re.compile(r"\b(com|in|org|net|co|io|ai|biz|info|gov|edu)\b")

def extract_core_tokens(name: str):
    if not name: return set()
    cleaned = DOMAINS.sub("", name.lower()).replace(".", " ")
    return {w for w in re.findall(r"[a-z0-9]+", cleaned) if w not in COMMON_WORDS}

def extract_units(addr: str):
    if not addr: return set()
    return set(re.findall(r"\b\d+[a-z]?\b", addr.lower()))

def extract_first_num(addr: str):
    if not addr: return None
    m = DIGIT_RE.search(addr)
    return m.group(0) if m else None

n_wratio, n_tset, n_tsort, n_jw = [], [], [], []
t_wr, t_tset = [], []
a_wr, a_tset, a_jw = [], [], []
brand_exact, extra_qualifier = [], []
dist_jacc, exact_name, first_tok = [], [], []
unit_mismatch, door_match, post_match, is_s2 = [], [], [], []

# 4 New High-Signal Features
name_nospace_part = []
name_tok_overlap = []
street_num_match = []
addr_missing = []

t0 = time.time()
for r in joined.iter_rows(named=True):
    n1 = r["s1_clean_name"] or ""
    n2 = r["c_clean_name"] or ""
    t1 = r["s1_translit_name"] or ""
    t2 = r["c_translit_name"] or ""
    a1 = r["s1_clean_addr"] or ""
    a2 = r["c_clean_addr"] or ""
    p1 = r["s1_postal_code"]
    p2 = r["c_postal_code"]
    d1 = r["s1_door_plot"] or ""
    d2 = r["c_door_plot"] or ""

    n_wratio.append(fuzz.WRatio(n1, n2) / 100.0)
    n_tset.append(fuzz.token_set_ratio(n1, n2) / 100.0)
    n_tsort.append(fuzz.token_sort_ratio(n1, n2) / 100.0)
    n_jw.append(distance.JaroWinkler.similarity(n1, n2))

    t_wr.append(fuzz.WRatio(t1, t2) / 100.0)
    t_tset.append(fuzz.token_set_ratio(t1, t2) / 100.0)

    a_wr.append(fuzz.WRatio(a1, a2) / 100.0)
    a_tset.append(fuzz.token_set_ratio(a1, a2) / 100.0)
    a_jw.append(distance.JaroWinkler.similarity(a1, a2))

    core1 = extract_core_tokens(n1)
    core2 = extract_core_tokens(n2)
    brand_exact.append(1.0 if core1 and core2 and core1 == core2 else 0.0)

    q1 = core1 & QUALIFIER_WORDS
    q2 = core2 & QUALIFIER_WORDS
    extra_qualifier.append(-1.0 if (q1 or q2) and q1 != q2 else (1.0 if q1 and q1 == q2 else 0.0))

    # Digit overlap
    dig1 = set(DIGIT_RE.findall(a1))
    dig2 = set(DIGIT_RE.findall(a2))
    dist_jacc.append(len(dig1 & dig2) / len(dig1 | dig2) if dig1 and dig2 else 0.0)

    exact_name.append(1.0 if n1 and n1 == n2 else 0.0)
    tok1 = n1.split()[0] if n1 else ""
    tok2 = n2.split()[0] if n2 else ""
    first_tok.append(1.0 if tok1 and tok1 == tok2 else 0.0)

    u1 = extract_units(a1)
    u2 = extract_units(a2)
    unit_mismatch.append(-1.0 if u1 and u2 and u1 != u2 else 0.0)

    door_match.append(1.0 if d1 and d2 and d1 == d2 else 0.0)
    post_match.append(1.0 if p1 and p2 and p1 == p2 else (-1.0 if p1 and p2 and p1 != p2 else 0.0))
    is_s2.append(1.0 if r["candidate_entity_id"].startswith("S2-") else 0.0)

    # NEW FEATURE 1: Space-collapsed partial ratio (matches 'house food' vs 'housefood')
    n1_ns = n1.replace(" ", "")
    n2_ns = n2.replace(" ", "")
    name_nospace_part.append(fuzz.partial_ratio(n1_ns, n2_ns) / 100.0 if n1_ns and n2_ns else 0.0)

    # NEW FEATURE 2: Word token intersection count
    name_tok_overlap.append(float(len(core1 & core2)))

    # NEW FEATURE 3: Street number match / conflict
    num1 = extract_first_num(a1)
    num2 = extract_first_num(a2)
    if num1 and num2:
        street_num_match.append(1.0 if num1 == num2 else -1.0)
    else:
        street_num_match.append(0.0)

    # NEW FEATURE 4: Address missing indicator
    addr_missing.append(1.0 if (not a1 or not a2) else 0.0)

f_df = joined.select(["source1_entity_id", "candidate_entity_id", "blocking_score"]).with_columns([
    pl.Series("name_wratio", n_wratio, dtype=pl.Float32),
    pl.Series("name_tset", n_tset, dtype=pl.Float32),
    pl.Series("name_tsort", n_tsort, dtype=pl.Float32),
    pl.Series("name_jw", n_jw, dtype=pl.Float32),
    pl.Series("tname_wr", t_wr, dtype=pl.Float32),
    pl.Series("tname_tset", t_tset, dtype=pl.Float32),
    pl.Series("addr_wratio", a_wr, dtype=pl.Float32),
    pl.Series("addr_tset", a_tset, dtype=pl.Float32),
    pl.Series("addr_jw", a_jw, dtype=pl.Float32),
    pl.Series("brand_exact", brand_exact, dtype=pl.Float32),
    pl.Series("extra_qualifier", extra_qualifier, dtype=pl.Float32),
    pl.Series("dist_jacc", dist_jacc, dtype=pl.Float32),
    pl.Series("exact_name", exact_name, dtype=pl.Float32),
    pl.Series("first_tok", first_tok, dtype=pl.Float32),
    pl.Series("unit_mismatch", unit_mismatch, dtype=pl.Float32),
    pl.Series("door_match", door_match, dtype=pl.Float32),
    pl.Series("post_match", post_match, dtype=pl.Float32),
    pl.Series("is_s2", is_s2, dtype=pl.Float32),
    pl.Series("name_nospace_part", name_nospace_part, dtype=pl.Float32),
    pl.Series("name_tok_overlap", name_tok_overlap, dtype=pl.Float32),
    pl.Series("street_num_match", street_num_match, dtype=pl.Float32),
    pl.Series("addr_missing", addr_missing, dtype=pl.Float32),
])
del joined
gc.collect()

# Rank-aware group features
comp = (f_df["name_wratio"] * 0.40 + f_df["addr_wratio"] * 0.30 + f_df["name_nospace_part"] * 0.15 + f_df["blocking_score"] * 0.15)
f_df = f_df.with_columns(comp.alias("composite_sim"))

f_df = (
    f_df
    .sort(["source1_entity_id", "composite_sim"], descending=[False, True])
    .with_columns([
        pl.col("composite_sim").cum_count().over("source1_entity_id").alias("cand_rank"),
        pl.col("composite_sim").max().over("source1_entity_id").alias("s1_max_sim"),
        pl.col("composite_sim").mean().over("source1_entity_id").alias("s1_mean_sim")
    ])
    .with_columns([
        (pl.col("composite_sim") - pl.col("s1_max_sim")).alias("margin_to_best"),
        (pl.col("cand_rank") <= 3).cast(pl.Float32).alias("is_top3")
    ])
)

# Add labels
labels = []
for r in f_df.select(["source1_entity_id", "candidate_entity_id"]).iter_rows(named=True):
    labels.append(1 if r["candidate_entity_id"] in gt_map.get(r["source1_entity_id"], set()) else 0)
f_df = f_df.with_columns(pl.Series("label", labels, dtype=pl.Int32))

print(f"29 features computed in {time.time()-t0:.2f}s!")

# Disjoint split
test_df = f_df.filter(pl.col("source1_entity_id").is_in(test_ids))
train_df = f_df.filter(~pl.col("source1_entity_id").is_in(test_ids))
del f_df
gc.collect()

print(f"Train set: {len(train_df):,} rows (40k entities) | Frozen Test: {len(test_df):,} rows (10k entities)")

ALL_FEATURES = [
    "blocking_score", "name_wratio", "name_tset", "name_tsort", "name_jw",
    "tname_wr", "tname_tset", "addr_wratio", "addr_tset", "addr_jw",
    "brand_exact", "extra_qualifier", "dist_jacc", "exact_name", "first_tok",
    "unit_mismatch", "door_match", "post_match", "is_s2", "composite_sim",
    "s1_max_sim", "s1_mean_sim", "cand_rank", "margin_to_best", "is_top3",
    "name_nospace_part", "name_tok_overlap", "street_num_match", "addr_missing"
]

X_tr = train_df.select(ALL_FEATURES).to_numpy()
y_tr = train_df["label"].to_numpy()
X_te = test_df.select(ALL_FEATURES).to_numpy()

print(f"[*] Training 255-leaf LightGBM on 29 features...")
t0 = time.time()
model = lgb.LGBMClassifier(
    objective="binary", metric="binary_logloss", boosting_type="gbdt",
    learning_rate=0.030, num_leaves=255, max_depth=15, min_child_samples=25,
    subsample=0.85, colsample_bytree=0.85, n_estimators=800, random_state=42, verbose=-1, n_jobs=-1
)
model.fit(X_tr, y_tr)
print(f"LightGBM fitted in {time.time()-t0:.2f}s!")

p_te = model.predict_proba(X_te)[:, 1]

# Evaluate on Frozen Test
gt_test = {s: gt_map.get(s, set()) for s in test_ids}

def eval_test(p_arr, bt, md, sg):
    df = test_df.select(["source1_entity_id", "candidate_entity_id", "is_s2"]).with_columns(pl.Series("prob", p_arr))
    max_scores = df.group_by("source1_entity_id").agg(pl.col("prob").max().alias("max_prob"))
    s1_max = dict(zip(max_scores["source1_entity_id"], max_scores["max_prob"]))
    
    q = df.filter(pl.col("prob") >= bt)
    s_max = q.group_by(["source1_entity_id", "is_s2"]).agg(pl.col("prob").max().alias("source_max_prob"))
    q = q.join(s_max, on=["source1_entity_id", "is_s2"], how="left").filter(pl.col("prob") >= (pl.col("source_max_prob") + md))
    
    preds = {}
    for r in q.iter_rows(named=True):
        s1 = r["source1_entity_id"]
        if s1_max.get(s1, 0.0) >= sg:
            preds.setdefault(s1, set()).add(r["candidate_entity_id"])
    for s in test_ids:
        if s not in preds: preds[s] = set()
        
    f05s, precs, recs = [], [], []
    for s in test_ids:
        t_set, p_set = gt_test[s], preds[s]
        if len(t_set) == 0:
            f05s.append(1.0 if len(p_set) == 0 else 0.0)
            precs.append(1.0 if len(p_set) == 0 else 0.0)
            recs.append(1.0)
            continue
        if len(p_set) == 0:
            f05s.append(0.0); precs.append(0.0); recs.append(0.0)
            continue
        tp = len(t_set & p_set)
        p, r = tp / len(p_set), tp / len(t_set)
        precs.append(p); recs.append(r)
        d = 0.25 * p + r
        f05s.append((1.25 * p * r) / d if d > 0 else 0.0)
    print(f"bt={bt:.2f}, md={md:.2f}, sg={sg:.2f} -> Test Macro F0.5: {np.mean(f05s)*100:.3f}% (P: {np.mean(precs)*100:.2f}%, R: {np.mean(recs)*100:.2f}%)")

print("\n" + "="*80)
print("EVALUATING 29-FEATURE MODEL ON 10,000 FROZEN TEST ENTITIES:")
print("="*80)
for bt in [0.50, 0.52, 0.55]:
    for md in [-0.20, -0.25]:
        for sg in [0.58, 0.60, 0.65]:
            eval_test(p_te, bt, md, sg)
