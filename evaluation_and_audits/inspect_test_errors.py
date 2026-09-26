import polars as pl
import numpy as np
import lightgbm as lgb

FEATURES = [
    "blocking_score", "name_wratio", "name_tset", "name_tsort", "name_jw",
    "tname_wr", "tname_tset", "addr_wratio", "addr_tset", "addr_jw",
    "brand_exact", "extra_qualifier", "dist_jacc", "exact_name", "first_tok",
    "unit_mismatch", "door_match", "post_match", "is_s2", "composite_sim",
    "s1_max_sim", "s1_mean_sim", "cand_rank", "margin_to_best", "is_top3"
]

print("[*] Loading cached tables...")
feat_train = pl.read_parquet("cache_feat_train_50k.parquet")
feat_test = pl.read_parquet("cache_feat_test_50k.parquet")

X_tr = feat_train.select(FEATURES).to_numpy()
y_tr = feat_train["label"].to_numpy()
X_te = feat_test.select(FEATURES).to_numpy()
y_te = feat_test["label"].to_numpy()

test_ids = set(feat_test["source1_entity_id"].unique().to_list())

gt_test = {}
for r in feat_test.filter(pl.col("label") == 1).iter_rows(named=True):
    gt_test.setdefault(r["source1_entity_id"], set()).add(r["candidate_entity_id"])
for s in test_ids:
    if s not in gt_test:
        gt_test[s] = set()

print("[*] Training LightGBM...")
model = lgb.LGBMClassifier(
    objective="binary", metric="binary_logloss", boosting_type="gbdt",
    learning_rate=0.035, num_leaves=127, max_depth=13, min_child_samples=30,
    subsample=0.85, colsample_bytree=0.85, n_estimators=600, random_state=42, verbose=-1, n_jobs=-1
)
model.fit(X_tr, y_tr)
p_te = model.predict_proba(X_te)[:, 1]

# Decision boundary
base_t = 0.52
margin_d = -0.20
s_gate = 0.60

df = feat_test.select(["source1_entity_id", "candidate_entity_id", "is_s2"]).with_columns(pl.Series("prob", p_te))
max_scores = df.group_by("source1_entity_id").agg(pl.col("prob").max().alias("max_prob"))
s1_max = dict(zip(max_scores["source1_entity_id"], max_scores["max_prob"]))

q = df.filter(pl.col("prob") >= base_t)
s_max = q.group_by(["source1_entity_id", "is_s2"]).agg(pl.col("prob").max().alias("source_max_prob"))
q = q.join(s_max, on=["source1_entity_id", "is_s2"], how="left").filter(pl.col("prob") >= (pl.col("source_max_prob") + margin_d))

preds = {}
for r in q.iter_rows(named=True):
    s1 = r["source1_entity_id"]
    if s1_max.get(s1, 0.0) >= s_gate:
        preds.setdefault(s1, set()).add(r["candidate_entity_id"])
for s in test_ids:
    if s not in preds:
        preds[s] = set()

# Error breakdown
false_singletons = [] # True matches existed, but predicted empty
hallucinated_singletons = [] # True singleton, but predicted matches
partial_matches = [] # Some matches right, some wrong
perfect_matches = []
pure_false_positives = [] # Non-singleton, but all predicted were wrong

for s in test_ids:
    t_set = gt_test[s]
    p_set = preds[s]
    if len(t_set) == 0:
        if len(p_set) == 0:
            perfect_matches.append(s)
        else:
            hallucinated_singletons.append((s, p_set))
    else:
        if len(p_set) == 0:
            false_singletons.append((s, t_set))
        elif t_set == p_set:
            perfect_matches.append(s)
        elif len(t_set & p_set) == 0:
            pure_false_positives.append((s, t_set, p_set))
        else:
            partial_matches.append((s, t_set, p_set))

print(f"\n=======================================================")
print(f"ERROR BREAKDOWN ACROSS {len(test_ids):,} FROZEN TEST ENTITIES")
print(f"=======================================================")
print(f"Perfect Entities:           {len(perfect_matches):,} ({len(perfect_matches)/len(test_ids)*100:.2f}%)")
print(f"False Singletons (missed):  {len(false_singletons):,} ({len(false_singletons)/len(test_ids)*100:.2f}%)")
print(f"Hallucinated Matches on S:  {len(hallucinated_singletons):,} ({len(hallucinated_singletons)/len(test_ids)*100:.2f}%)")
print(f"Partial Match Entities:     {len(partial_matches):,} ({len(partial_matches)/len(test_ids)*100:.2f}%)")
print(f"Completely Wrong Entities:  {len(pure_false_positives):,} ({len(pure_false_positives)/len(test_ids)*100:.2f}%)")

# Inspect a few false singletons
print("\nSample False Singletons (Why were they missed?):")
for s, t_set in false_singletons[:5]:
    cands_for_s = feat_test.filter(pl.col("source1_entity_id") == s)
    t_rows = cands_for_s.filter(pl.col("candidate_entity_id").is_in(t_set))
    print(f"  Entity {s}: True targets = {t_set}")
    print(f"    Candidates in pool: {len(cands_for_s)} | True targets in pool: {len(t_rows)}")
    if len(t_rows) > 0:
        p_sub = model.predict_proba(t_rows.select(FEATURES).to_numpy())[:, 1]
        print(f"    Model prob for true targets: {p_sub}")
        print(f"    Max prob for entity: {s1_max.get(s, 0.0):.4f}")

# Inspect a few hallucinated singletons
print("\nSample Hallucinated Matches on Singletons (Why were false positives accepted?):")
for s, p_set in hallucinated_singletons[:5]:
    cands_for_s = feat_test.filter(pl.col("source1_entity_id") == s)
    p_rows = cands_for_s.filter(pl.col("candidate_entity_id").is_in(p_set))
    print(f"  Singleton {s} falsely matched with {p_set}:")
    p_sub = model.predict_proba(p_rows.select(FEATURES).to_numpy())[:, 1]
    print(f"    Model prob for false targets: {p_sub}")
