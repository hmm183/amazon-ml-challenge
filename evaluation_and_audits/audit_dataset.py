"""
audit_dataset.py
Verifies file existence, row counts, schema, nulls, unique IDs, country distribution,
and ground-truth match stats on the ACTUAL competition dataset in student_resource/dataset/.
"""
import os
import json
from pathlib import Path
import polars as pl
import numpy as np

DATASET_DIR = "student_resource/dataset"

files = [
    ("Train S1", os.path.join(DATASET_DIR, "train", "train_source1.tsv")),
    ("Train S2", os.path.join(DATASET_DIR, "train", "train_source2.tsv")),
    ("Train S3", os.path.join(DATASET_DIR, "train", "train_source3.tsv")),
    ("Ground Truth", os.path.join(DATASET_DIR, "train", "train_ground_truth.tsv")),
    ("Test S1", os.path.join(DATASET_DIR, "test", "test_source1.tsv")),
    ("Test S2", os.path.join(DATASET_DIR, "test", "test_source2.tsv")),
    ("Test S3", os.path.join(DATASET_DIR, "test", "test_source3.tsv")),
]

results = []

print("=== PART 2: DATASET VERIFICATION ===")

for label, path in files:
    exists = os.path.exists(path)
    size_mb = os.path.getsize(path) / (1024 * 1024) if exists else 0
    print(f"\n[*] Auditing {label} ({path}) - Exists: {exists} ({size_mb:.2f} MB)...")
    
    if not exists:
        results.append({
            "name": label, "exists": False, "rows": 0, "cols": 0, "unique_ids": 0, "missing_pct": 0
        })
        continue

    # Use polars scan / read for speed
    df = pl.read_csv(path, separator="\t", truncate_ragged_lines=True)
    n_rows = len(df)
    n_cols = len(df.columns)
    
    id_col = df.columns[0]
    n_unique = df[id_col].n_unique()
    
    # Calculate nulls / missing across all cells
    null_count = sum(df[col].null_count() for col in df.columns)
    # Also check empty strings
    empty_count = sum((df[col] == "").sum() for col in df.columns if df[col].dtype == pl.Utf8)
    total_cells = n_rows * n_cols
    missing_pct = ((null_count + empty_count) / total_cells) * 100 if total_cells > 0 else 0
    
    entry = {
        "name": label,
        "path": path,
        "size_mb": size_mb,
        "rows": n_rows,
        "columns": df.columns,
        "dtypes": [str(t) for t in df.dtypes],
        "unique_ids": n_unique,
        "missing_pct": missing_pct
    }
    
    if "country" in df.columns:
        entry["country_dist"] = df["country"].value_counts().to_dicts()
        print(f"    Country dist: {entry['country_dist']}")
        
    print(f"    Rows: {n_rows:,} | Cols: {n_cols} | Unique IDs: {n_unique:,} | Missing%: {missing_pct:.2f}%")
    results.append(entry)

# Deep dive on Ground Truth
gt_path = os.path.join(DATASET_DIR, "train", "train_ground_truth.tsv")
print("\n[*] Auditing Ground Truth distribution...")
df_gt = pl.read_csv(gt_path, separator="\t")

# Parse matches
singletons = 0
total_links = 0
match_counts = []

for m in df_gt["matched_entity_ids"]:
    if m is None or m == "" or str(m).strip() == "" or str(m) == "null":
        singletons += 1
        match_counts.append(0)
    else:
        ids = [x.strip() for x in str(m).split(",") if x.strip()]
        cnt = len(ids)
        if cnt == 0:
            singletons += 1
        total_links += cnt
        match_counts.append(cnt)

gt_stats = {
    "total_s1_entities": len(df_gt),
    "total_true_links": total_links,
    "singletons": singletons,
    "singleton_pct": (singletons / len(df_gt)) * 100,
    "mean_matches": float(np.mean(match_counts)),
    "median_matches": float(np.median(match_counts)),
    "max_matches": int(np.max(match_counts)),
    "min_matches": int(np.min(match_counts)),
    "p95_matches": float(np.percentile(match_counts, 95))
}

print(f"    Total Ground Truth Entities: {gt_stats['total_s1_entities']:,}")
print(f"    Total True Links:            {gt_stats['total_true_links']:,}")
print(f"    Singletons:                  {gt_stats['singletons']:,} ({gt_stats['singleton_pct']:.2f}%)")
print(f"    Mean Matches:                {gt_stats['mean_matches']:.2f}")
print(f"    Median Matches:              {gt_stats['median_matches']:.1f}")
print(f"    Max Matches per S1:          {gt_stats['max_matches']}")
print(f"    95th percentile:             {gt_stats['p95_matches']:.1f}")

out_data = {
    "dataset_audit": results,
    "ground_truth_stats": gt_stats
}

with open(str(Path(__file__).resolve().parent / "results" / "dataset_audit_results.json"), "w", encoding="utf-8") as f:
    json.dump(out_data, f, indent=2, default=str)

print("\n[+] Audit written to dataset_audit_results.json")
