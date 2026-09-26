"""
test_france_inference.py
Verify end-to-end full inference on France test partition (259,452 S1 records)
"""
import sys
import time
from pathlib import Path
import polars as pl
import numpy as np

# Force UTF-8 stdout
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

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

print("[*] Benchmarking France Test Inference...")
t0 = time.perf_counter()

# Fast read using scan_csv
s1_fr = pl.scan_csv("student_resource/dataset/test/test_source1.tsv", separator="\t").filter(pl.col("country") == "France").collect()
s2_fr = pl.scan_csv("student_resource/dataset/test/test_source2.tsv", separator="\t").filter(pl.col("country") == "France").collect()
s3_fr = pl.scan_csv("student_resource/dataset/test/test_source3.tsv", separator="\t").filter(pl.col("country") == "France").collect()

print(f"[+] Loaded France raw: S1={len(s1_fr):,}, S2={len(s2_fr):,}, S3={len(s3_fr):,} in {time.perf_counter() - t0:.2f}s")

t1 = time.perf_counter()
p_s1 = preprocess_dataframe(s1_fr)
p_s2 = preprocess_dataframe(s2_fr)
p_s3 = preprocess_dataframe(s3_fr)
print(f"[+] Preprocessed France tables in {time.perf_counter() - t1:.2f}s")

t2 = time.perf_counter()
print("[*] Running 3-pass blocking for France S1 -> S2 (top_k=20)...")
cands_s2 = block_country_partition(p_s1, p_s2, top_k=20)
print(f"[+] S2 candidates: {len(cands_s2):,} pairs in {time.perf_counter() - t2:.2f}s")

t3 = time.perf_counter()
print("[*] Running 3-pass blocking for France S1 -> S3 (top_k=20)...")
cands_s3 = block_country_partition(p_s1, p_s3, top_k=20)
print(f"[+] S3 candidates: {len(cands_s3):,} pairs in {time.perf_counter() - t3:.2f}s")

print(f"\n[+] Total France Candidate Blocking completed in {(time.perf_counter() - t0)/60:.2f} mins.")
