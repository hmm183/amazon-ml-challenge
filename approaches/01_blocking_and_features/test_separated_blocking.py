"""
test_separated_blocking.py
Compares joint S23 blocking vs separate S1-S2 and S1-S3 blocking.
"""
import sys
from pathlib import Path
import polars as pl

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
from src.evaluate import compute_blocking_recall

print("[*] Loading real S1 sample and Ground Truth...")
s1_real = pl.read_csv("student_resource/dataset/train/train_source1.tsv", separator="\t", n_rows=2000)
s1_ids = set(s1_real["entity_id"])

gt_matches = (
    pl.scan_csv("student_resource/dataset/train/train_ground_truth.tsv", separator="\t")
    .filter(pl.col("source1_entity_id").is_in(s1_ids))
    .collect()
)

gt_map = {}
all_match_ids = set()
s2_true = 0
s3_true = 0
for r in gt_matches.iter_rows(named=True):
    s1_id = r["source1_entity_id"]
    raw = r["matched_entity_ids"]
    if raw and str(raw).strip() and str(raw) != "null":
        ids = {x.strip() for x in str(raw).split(",") if x.strip()}
        gt_map[s1_id] = ids
        all_match_ids.update(ids)
        for x in ids:
            if x.startswith("S2-"): s2_true += 1
            elif x.startswith("S3-"): s3_true += 1
    else:
        gt_map[s1_id] = set()

for s1_id in s1_ids:
    if s1_id not in gt_map:
        gt_map[s1_id] = set()

print(f"Total True Links: {s2_true + s3_true} (S2: {s2_true}, S3: {s3_true})")

target_s2 = {x for x in all_match_ids if x.startswith("S2-")}
target_s3 = {x for x in all_match_ids if x.startswith("S3-")}

s2_targets = pl.scan_csv("student_resource/dataset/train/train_source2.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s2)).collect()
s3_targets = pl.scan_csv("student_resource/dataset/train/train_source3.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s3)).collect()
s2_bg = pl.read_csv("student_resource/dataset/train/train_source2.tsv", separator="\t", n_rows=250000)
s3_bg = pl.read_csv("student_resource/dataset/train/train_source3.tsv", separator="\t", n_rows=250000)

df_s2 = pl.concat([s2_targets, s2_bg]).unique(subset=["entity_id"])
df_s3 = pl.concat([s3_targets, s3_bg]).unique(subset=["entity_id"])

p_s1 = preprocess_dataframe(s1_real)
p_s2 = preprocess_dataframe(df_s2)
p_s3 = preprocess_dataframe(df_s3)

# Test separate blocking vs combined
countries = p_s1["country"].unique().to_list()

for k_per_source in [15, 20, 25]:
    cands = []
    for c in countries:
        if c is None: continue
        sub1 = p_s1.filter(pl.col("country") == c)
        sub2 = p_s2.filter(pl.col("country") == c)
        sub3 = p_s3.filter(pl.col("country") == c)
        
        c2 = block_country_partition(sub1, sub2, top_k=k_per_source)
        c3 = block_country_partition(sub1, sub3, top_k=k_per_source)
        cands.extend([c2, c3])
    
    cand_all = pl.concat(cands).unique(subset=["source1_entity_id", "candidate_entity_id"])
    cand_dict = {}
    for r in cand_all.iter_rows(named=True):
        cand_dict.setdefault(r["source1_entity_id"], set()).add(r["candidate_entity_id"])
    rec = compute_blocking_recall(cand_dict, gt_map)
    print(f"Separate K={k_per_source} per source (Total {k_per_source*2}/entity): Pairs = {len(cand_all):,}, Recall = {rec['blocking_recall']*100:.2f}%, Captured = {rec['captured_links']}/{rec['total_true_links']}")
