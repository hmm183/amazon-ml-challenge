"""
inspect_missed_blocking.py
Inspect the 107 missed ground truth pairs to determine what patterns were missed.
"""
import sys
from pathlib import Path
import polars as pl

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

s1_real = pl.read_csv("student_resource/dataset/train/train_source1.tsv", separator="\t", n_rows=2000)
s1_ids = set(s1_real["entity_id"])

gt_matches = (
    pl.scan_csv("student_resource/dataset/train/train_ground_truth.tsv", separator="\t")
    .filter(pl.col("source1_entity_id").is_in(s1_ids))
    .collect()
)

gt_pairs = set()
all_match_ids = set()
for r in gt_matches.iter_rows(named=True):
    s1_id = r["source1_entity_id"]
    raw = r["matched_entity_ids"]
    if raw and str(raw).strip() and str(raw) != "null":
        for x in str(raw).split(","):
            if x.strip():
                gt_pairs.add((s1_id, x.strip()))
                all_match_ids.add(x.strip())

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

countries = p_s1["country"].unique().to_list()
cands = []
for c in countries:
    if c is None: continue
    sub1 = p_s1.filter(pl.col("country") == c)
    sub2 = p_s2.filter(pl.col("country") == c)
    sub3 = p_s3.filter(pl.col("country") == c)
    cands.append(block_country_partition(sub1, sub2, top_k=25))
    cands.append(block_country_partition(sub1, sub3, top_k=25))

cand_all = pl.concat(cands).unique(subset=["source1_entity_id", "candidate_entity_id"])
found_pairs = {(r["source1_entity_id"], r["candidate_entity_id"]) for r in cand_all.iter_rows(named=True)}

missed = gt_pairs - found_pairs
print(f"Total Missed Pairs: {len(missed)}")

# Look up details of 10 missed pairs
p_s23 = pl.concat([p_s2, p_s3], how="vertical_relaxed")
s1_lookup = {r["entity_id"]: r for r in p_s1.iter_rows(named=True)}
s23_lookup = {r["entity_id"]: r for r in p_s23.iter_rows(named=True)}

def safe_s(v):
    if v is None: return ""
    return str(v).encode("ascii", errors="replace").decode("ascii")

category_counts = {}
for s1, c in list(missed):
    r1 = s1_lookup.get(s1, {})
    r2 = s23_lookup.get(c, {})
    # Determine reason
    p1 = r1.get('postal_code')
    p2 = r2.get('postal_code')
    c1 = r1.get('country')
    c2 = r2.get('country')
    
    if c1 != c2:
        cat = "Country mismatch"
    elif not p1 or not p2:
        cat = "Missing postal code"
    elif p1 != p2:
        cat = "Different postal code"
    else:
        cat = "Same postal code (Name/Addr low sim)"
    category_counts[cat] = category_counts.get(cat, 0) + 1

print("\n" + "="*50 + " MISSED PAIRS ROOT CAUSE BREAKDOWN " + "="*50)
for cat, count in sorted(category_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"  {cat}: {count} ({count/len(missed)*100:.1f}%)")

print("\n" + "="*50 + " FIRST 10 MISSED EXAMPLES " + "="*50)
for s1, c in list(missed)[:10]:
    r1 = s1_lookup.get(s1, {})
    r2 = s23_lookup.get(c, {})
    print("-" * 50)
    print(f"S1 ({s1}) [{safe_s(r1.get('country'))}]:")
    print(f"  Raw Name:   {safe_s(r1.get('business_name'))}")
    print(f"  Clean Name: {safe_s(r1.get('clean_name'))}")
    print(f"  Raw Addr:   {safe_s(r1.get('business_address'))}")
    print(f"  Clean Addr: {safe_s(r1.get('clean_addr'))}")
    print(f"  Post:       {safe_s(r1.get('postal_code'))}")
    print(f"Cand ({c}) [{safe_s(r2.get('country'))}]:")
    print(f"  Raw Name:   {safe_s(r2.get('business_name'))}")
    print(f"  Clean Name: {safe_s(r2.get('clean_name'))}")
    print(f"  Raw Addr:   {safe_s(r2.get('business_address'))}")
    print(f"  Clean Addr: {safe_s(r2.get('clean_addr'))}")
    print(f"  Post:       {safe_s(r2.get('postal_code'))}")

