"""
test_real_blocking.py
Audits the 3-pass blocking engine on REAL full competition data.
Selects real Source 1 entities from train_source1.tsv and evaluates against real S2/S3 records.
"""
import time
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn
import numpy as np

print("[*] Loading real S1 sample...")
s1_real = pl.read_csv("student_resource/dataset/train/train_source1.tsv", separator="\t", n_rows=2000)
s1_ids = set(s1_real["entity_id"])

print("[*] Scanning Ground Truth for these 2,000 S1 IDs...")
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

print(f"Sample has {len(s1_ids)} S1 entities with {total_true_links} true target matches.")
target_s2 = {x for x in all_match_ids if x.startswith("S2-")}
target_s3 = {x for x in all_match_ids if x.startswith("S3-")}
print(f"  Target S2 matches: {len(target_s2)} | Target S3 matches: {len(target_s3)}")

# Load a slice of S2 and S3 containing all targets plus 500,000 real negative records
print("[*] Loading real S2/S3 pool...")
# Target matches
s2_targets = pl.scan_csv("student_resource/dataset/train/train_source2.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s2)).collect()
s3_targets = pl.scan_csv("student_resource/dataset/train/train_source3.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s3)).collect()

# Background negatives
s2_bg = pl.read_csv("student_resource/dataset/train/train_source2.tsv", separator="\t", n_rows=250000)
s3_bg = pl.read_csv("student_resource/dataset/train/train_source3.tsv", separator="\t", n_rows=250000)

df_s2 = pl.concat([s2_targets, s2_bg]).unique(subset=["entity_id"])
df_s3 = pl.concat([s3_targets, s3_bg]).unique(subset=["entity_id"])

print(f"Candidate pool: {len(df_s2):,} S2 rows (contains {len(s2_targets)} targets) | {len(df_s3):,} S3 rows (contains {len(s3_targets)} targets)")
print(f"Total candidate database size: {len(df_s2) + len(df_s3):,} real records.")

import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "code" / "business_entity_resolution"))

from src.preprocess import preprocess_dataframe
from src.blocking import run_blocking

print("[*] Preprocessing real records...")
p_s1 = preprocess_dataframe(s1_real)
p_s2 = preprocess_dataframe(df_s2)
p_s3 = preprocess_dataframe(df_s3)

print(f"[*] Running 3-Pass Blocker (K=25) on 2,000 S1 queries against {len(df_s2) + len(df_s3):,} real records...")
t0 = time.perf_counter()
cand_df = run_blocking(p_s1, p_s2, p_s3, top_k=25)
t_elapsed = time.perf_counter() - t0
print(f"Blocking completed in {t_elapsed:.2f}s! Generated {len(cand_df):,} candidate pairs.")

# Evaluate recall
cand_map = {}
for r in cand_df.iter_rows(named=True):
    cand_map.setdefault(r["source1_entity_id"], set()).add(r["candidate_entity_id"])

captured = sum(len(gt_map[s1_id] & cand_map.get(s1_id, set())) for s1_id in s1_ids)
recall = captured / total_true_links if total_true_links > 0 else 0

print(f"\n[+] REAL FULL-DATASET BLOCKING RECALL: {recall*100:.2f}% ({captured}/{total_true_links} captured)")
