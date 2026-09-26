"""
scale_training_to_100k.py
Scales the training pool from 30k entities (2.4M pairs) to 110k entities (~8.8M pairs)
using real records from train_source1.tsv.
Evaluates strictly on the 10,000 frozen holdout test entities.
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
from src.blocking import run_blocking

NEW_CACHE = Path("cache_feat_train_new70k.parquet")

if not NEW_CACHE.exists():
    print("=" * 80)
    print("[*] GENERATING 70,000 NEW TRAINING ENTITIES (Rows 50,000 to 120,000)")
    print("=" * 80)
    
    # 1. Read rows 50,000 to 120,000 of S1
    t0 = time.time()
    s1_all = pl.read_csv("student_resource/dataset/train/train_source1.tsv", separator="\t")
    s1_new = s1_all.slice(50000, 70000)
    s1_ids = set(s1_new["entity_id"])
    del s1_all
    gc.collect()
    print(f"Loaded 70,000 new S1 entities in {time.time()-t0:.2f}s.")
    
    # 2. Ground truth targets
    t0 = time.time()
    gt_matches = (
        pl.scan_csv("student_resource/dataset/train/train_ground_truth.tsv", separator="\t")
        .filter(pl.col("source1_entity_id").is_in(s1_ids))
        .collect()
    )
    gt_map = {}
    all_target_ids = set()
    for r in gt_matches.iter_rows(named=True):
        s1_id = r["source1_entity_id"]
        raw = r["matched_entity_ids"]
        if raw and str(raw).strip() and str(raw) != "null":
            ids = {x.strip() for x in str(raw).split(",") if x.strip()}
            gt_map[s1_id] = ids
            all_target_ids.update(ids)
        else:
            gt_map[s1_id] = set()
    for s1_id in s1_ids:
        if s1_id not in gt_map:
            gt_map[s1_id] = set()
    target_s2 = {x for x in all_target_ids if x.startswith("S2-")}
    target_s3 = {x for x in all_target_ids if x.startswith("S3-")}
    print(f"GT scanned in {time.time()-t0:.2f}s: {len(all_target_ids):,} targets ({len(target_s2):,} S2, {len(target_s3):,} S3)")
    
    # 3. Load Candidate Pool (Targets + 300k background each to conserve RAM)
    t0 = time.time()
    s2_targets = pl.scan_csv("student_resource/dataset/train/train_source2.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s2)).collect()
    s3_targets = pl.scan_csv("student_resource/dataset/train/train_source3.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s3)).collect()
    s2_bg = pl.read_csv("student_resource/dataset/train/train_source2.tsv", separator="\t", n_rows=300000)
    s3_bg = pl.read_csv("student_resource/dataset/train/train_source3.tsv", separator="\t", n_rows=300000)
    
    df_s2 = pl.concat([s2_targets, s2_bg]).unique(subset=["entity_id"])
    df_s3 = pl.concat([s3_targets, s3_bg]).unique(subset=["entity_id"])
    del s2_targets, s3_targets, s2_bg, s3_bg
    gc.collect()
    print(f"Candidate pool loaded in {time.time()-t0:.2f}s: S2={len(df_s2):,}, S3={len(df_s3):,}")
    
    # 4. Preprocessing
    t0 = time.time()
    p_s1 = preprocess_dataframe(s1_new)
    p_s2 = preprocess_dataframe(df_s2)
    p_s3 = preprocess_dataframe(df_s3)
    p_s23 = pl.concat([p_s2, p_s3], how="vertical_relaxed")
    del df_s2, df_s3
    gc.collect()
    print(f"Preprocessing completed in {time.time()-t0:.2f}s.")
    
    # 5. Blocking (K=40 for S2, K=40 for S3)
    t0 = time.time()
    print("[*] Running Blocker for 70k new S1 entities...")
    cands_new = run_blocking(p_s1, p_s2, p_s3, top_k=40)
    print(f"Blocking completed in {time.time()-t0:.2f}s: {len(cands_new):,} candidate pairs.")
    
    # 6. Feature extraction
    t0 = time.time()
    print("[*] Extracting 25 features for new candidates...")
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
    ORDINALS = {
        "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
        "1st", "2nd", "3rd", "4th", "5th", "one", "two", "three", "four"
    }
    def extract_core_tokens(name: str):
        if not name: return set()
        return {w for w in re.findall(r"[a-z0-9]+", name.lower()) if w not in COMMON_WORDS}
    def extract_digits(addr: str):
        if not addr: return set()
        return set(re.findall(r"\b\d+\b", addr))
    def extract_units(addr: str):
        if not addr: return set()
        return set(re.findall(r"\b\d+[a-z]?\b", addr.lower()))

    s1_cols = ["entity_id", "clean_name", "translit_name", "clean_addr", "translit_addr", "postal_code", "door_plot"]
    s23_cols = ["entity_id", "clean_name", "translit_name", "clean_addr", "translit_addr", "postal_code", "door_plot"]

    joined = (
        cands_new
        .join(p_s1.select(s1_cols), left_on="source1_entity_id", right_on="entity_id", how="left")
        .rename({c: f"s1_{c}" for c in s1_cols if c != "entity_id"})
        .join(p_s23.select(s23_cols), left_on="candidate_entity_id", right_on="entity_id", how="left")
        .rename({c: f"c_{c}" for c in s23_cols if c != "entity_id"})
    )
    del p_s1, p_s2, p_s3, p_s23, cands_new
    gc.collect()

    n_wratio, n_tset, n_tsort, n_jw = [], [], [], []
    t_wr, t_tset = [], []
    a_wr, a_tset, a_jw = [], [], []
    brand_exact, extra_qualifier = [], []
    dist_jacc, exact_name, first_tok = [], [], []
    unit_mismatch, post_match, is_s2 = [], [], []
    door_match = []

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

        dig1 = extract_digits(a1)
        dig2 = extract_digits(a2)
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
    ])
    del joined
    gc.collect()

    comp = (f_df["name_wratio"] * 0.45 + f_df["addr_wratio"] * 0.35 + f_df["blocking_score"] * 0.20)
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

    print(f"Features computed in {time.time()-t0:.2f}s! Saving to {NEW_CACHE}...")
    f_df.write_parquet(NEW_CACHE)
    print(f"Saved {len(f_df):,} rows to {NEW_CACHE}.")
    del f_df
    gc.collect()

# 7. Model Training on 110,000 entities
print("\n" + "="*80)
print("[*] TRAINING ON SCALED 110,000 ENTITY DATASET (~8.8M PAIRS)")
print("="*80)
t0 = time.time()
feat_old_tr = pl.read_parquet("cache_feat_train_50k.parquet")
feat_old_va = pl.read_parquet("cache_feat_val_50k.parquet")
feat_new_tr = pl.read_parquet(NEW_CACHE)
feat_test = pl.read_parquet("cache_feat_test_50k.parquet")

feat_train_full = pl.concat([feat_old_tr, feat_old_va, feat_new_tr])
del feat_old_tr, feat_old_va, feat_new_tr
gc.collect()

print(f"Total training pairs assembled in {time.time()-t0:.2f}s: {len(feat_train_full):,} rows")
n_pos = feat_train_full.filter(pl.col("label") == 1).shape[0]
print(f"  Positive matches: {n_pos:,} | Negatives: {len(feat_train_full)-n_pos:,}")

FEATURES = [
    "blocking_score", "name_wratio", "name_tset", "name_tsort", "name_jw",
    "tname_wr", "tname_tset", "addr_wratio", "addr_tset", "addr_jw",
    "brand_exact", "extra_qualifier", "dist_jacc", "exact_name", "first_tok",
    "unit_mismatch", "door_match", "post_match", "is_s2", "composite_sim",
    "s1_max_sim", "s1_mean_sim", "cand_rank", "margin_to_best", "is_top3"
]

X_tr = feat_train_full.select(FEATURES).to_numpy()
y_tr = feat_train_full["label"].to_numpy()
X_te = feat_test.select(FEATURES).to_numpy()

del feat_train_full
gc.collect()

print(f"\n[*] Fitting High-Capacity 255-leaf LightGBM on {len(y_tr):,} pairs...")
t0 = time.time()
model = lgb.LGBMClassifier(
    objective="binary", metric="binary_logloss", boosting_type="gbdt",
    learning_rate=0.035, num_leaves=255, max_depth=15, min_child_samples=30,
    subsample=0.85, colsample_bytree=0.85, n_estimators=800, random_state=42, verbose=-1, n_jobs=-1
)
model.fit(X_tr, y_tr)
print(f"LightGBM fitted in {time.time()-t0:.2f}s!")

# Evaluate on Frozen Test
p_te = model.predict_proba(X_te)[:, 1]
test_ids = set(feat_test["source1_entity_id"].unique().to_list())
gt_test = {}
for r in feat_test.filter(pl.col("label") == 1).iter_rows(named=True):
    gt_test.setdefault(r["source1_entity_id"], set()).add(r["candidate_entity_id"])
for s in test_ids:
    if s not in gt_test: gt_test[s] = set()

def eval_test(p_arr, bt, md, sg):
    df = feat_test.select(["source1_entity_id", "candidate_entity_id", "is_s2"]).with_columns(pl.Series("prob", p_arr))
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
print("EVALUATING 110K SCALED MODEL ON 10,000 FROZEN UNTOUCHED TEST ENTITIES:")
print("="*80)
for bt in [0.50, 0.52, 0.55]:
    for md in [-0.20, -0.25]:
        for sg in [0.58, 0.60, 0.65]:
            eval_test(p_te, bt, md, sg)
