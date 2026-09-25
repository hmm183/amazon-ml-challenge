"""
create_chatgpt_sample.py
Extracts a small, stratified, representative mini-sample of the Amazon ML Challenge dataset
specifically designed to fit within ChatGPT / Claude / Gemini context windows and Code Interpreter limits.
"""

import os
import sys
import pandas as pd

def create_sample(
    dataset_dir="student_resource/dataset",
    output_dir="student_resource/chatgpt_sample",
    n_s1_train=500,
    n_s1_test=200
):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "train"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "test"), exist_ok=True)

    print(f"[*] Reading sample of {n_s1_train} Source 1 train records...")
    # Read stratified by country if possible
    s1_train_full = pd.read_csv(os.path.join(dataset_dir, "train", "train_source1.tsv"), sep="\t", nrows=20000)
    
    # Stratified sample: 60% US, 40% India
    n_us = int(n_s1_train * 0.6)
    n_in = n_s1_train - n_us
    
    s1_us = s1_train_full[s1_train_full["country"] == "US"].head(n_us)
    s1_in = s1_train_full[s1_train_full["country"] == "India"].head(n_in)
    s1_train_sample = pd.concat([s1_us, s1_in], ignore_index=True)
    
    s1_train_sample.to_csv(os.path.join(output_dir, "train", "train_source1.tsv"), sep="\t", index=False, encoding="utf-8")
    s1_ids = set(s1_train_sample["entity_id"])
    print(f"    Saved {len(s1_train_sample)} train S1 records.")

    print("[*] Filtering ground truth...")
    gt_chunks = []
    all_matched_ids = set()
    for chunk in pd.read_csv(os.path.join(dataset_dir, "train", "train_ground_truth.tsv"), sep="\t", chunksize=100000):
        hits = chunk[chunk["source1_entity_id"].isin(s1_ids)]
        if len(hits) > 0:
            gt_chunks.append(hits)
            for m in hits["matched_entity_ids"].dropna():
                for mid in str(m).split(","):
                    mid = mid.strip()
                    if mid:
                        all_matched_ids.add(mid)
        if len(gt_chunks) > 0 and sum(len(c) for c in gt_chunks) == len(s1_ids):
            break
    
    gt_sample = pd.concat(gt_chunks, ignore_index=True) if gt_chunks else pd.DataFrame()
    gt_sample.to_csv(os.path.join(output_dir, "train", "train_ground_truth.tsv"), sep="\t", index=False, encoding="utf-8")
    print(f"    Saved {len(gt_sample)} ground truth rows with {len(all_matched_ids)} total matched IDs.")

    # Target S2 and S3 IDs
    target_s2 = {x for x in all_matched_ids if x.startswith("S2-")}
    target_s3 = {x for x in all_matched_ids if x.startswith("S3-")}

    print(f"[*] Extracting matching Source 2 records (target: {len(target_s2)} matches + random negatives)...")
    s2_matches = []
    s2_negatives = []
    for chunk in pd.read_csv(os.path.join(dataset_dir, "train", "train_source2.tsv"), sep="\t", chunksize=100000):
        m = chunk[chunk["entity_id"].isin(target_s2)]
        if len(m) > 0:
            s2_matches.append(m)
        if len(s2_negatives) < 300:
            negs = chunk[~chunk["entity_id"].isin(target_s2)].head(100)
            s2_negatives.append(negs)
        if sum(len(c) for c in s2_matches) >= len(target_s2) and len(s2_negatives) >= 300:
            break
            
    s2_sample = pd.concat(s2_matches + s2_negatives, ignore_index=True).drop_duplicates(subset=["entity_id"])
    s2_sample.to_csv(os.path.join(output_dir, "train", "train_source2.tsv"), sep="\t", index=False, encoding="utf-8")
    print(f"    Saved {len(s2_sample)} train S2 records.")

    print(f"[*] Extracting matching Source 3 records (target: {len(target_s3)} matches + random negatives)...")
    s3_matches = []
    s3_negatives = []
    for chunk in pd.read_csv(os.path.join(dataset_dir, "train", "train_source3.tsv"), sep="\t", chunksize=100000):
        m = chunk[chunk["entity_id"].isin(target_s3)]
        if len(m) > 0:
            s3_matches.append(m)
        if len(s3_negatives) < 300:
            negs = chunk[~chunk["entity_id"].isin(target_s3)].head(100)
            s3_negatives.append(negs)
        if sum(len(c) for c in s3_matches) >= len(target_s3) and len(s3_negatives) >= 300:
            break

    s3_sample = pd.concat(s3_matches + s3_negatives, ignore_index=True).drop_duplicates(subset=["entity_id"])
    s3_sample.to_csv(os.path.join(output_dir, "train", "train_source3.tsv"), sep="\t", index=False, encoding="utf-8")
    print(f"    Saved {len(s3_sample)} train S3 records.")

    print(f"[*] Extracting test set samples (including France)...")
    s1_test_full = pd.read_csv(os.path.join(dataset_dir, "test", "test_source1.tsv"), sep="\t", nrows=20000)
    # Stratified test: US, India, France
    s1_test_fr = s1_test_full[s1_test_full["country"] == "France"].head(int(n_s1_test * 0.3))
    s1_test_in = s1_test_full[s1_test_full["country"] == "India"].head(int(n_s1_test * 0.4))
    s1_test_us = s1_test_full[s1_test_full["country"] == "US"].head(n_s1_test - len(s1_test_fr) - len(s1_test_in))
    s1_test_sample = pd.concat([s1_test_fr, s1_test_in, s1_test_us], ignore_index=True)
    s1_test_sample.to_csv(os.path.join(output_dir, "test", "test_source1.tsv"), sep="\t", index=False, encoding="utf-8")

    # First 1000 rows of test S2 and test S3
    s2_test_sample = pd.read_csv(os.path.join(dataset_dir, "test", "test_source2.tsv"), sep="\t", nrows=1000)
    s2_test_sample.to_csv(os.path.join(output_dir, "test", "test_source2.tsv"), sep="\t", index=False, encoding="utf-8")

    s3_test_sample = pd.read_csv(os.path.join(dataset_dir, "test", "test_source3.tsv"), sep="\t", nrows=1000)
    s3_test_sample.to_csv(os.path.join(output_dir, "test", "test_source3.tsv"), sep="\t", index=False, encoding="utf-8")
    print(f"    Saved test samples ({len(s1_test_sample)} S1, {len(s2_test_sample)} S2, {len(s3_test_sample)} S3).")

    print("\n[+] SUCCESS! Mini-sample created in:", output_dir)
    print("    File sizes:")
    total_sz = 0
    for root, _, files in os.walk(output_dir):
        for f in files:
            p = os.path.join(root, f)
            sz = os.path.getsize(p)
            total_sz += sz
            print(f"    - {p}: {sz / 1024:.1f} KB")
    print(f"    Total size: {total_sz / 1024:.1f} KB (easily fits in ChatGPT upload limit!)")

if __name__ == "__main__":
    create_sample()
