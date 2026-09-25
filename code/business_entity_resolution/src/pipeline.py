"""
Master End-to-End Pipeline for Amazon ML Challenge 2026.
Orchestrates preprocessing, blocking, feature extraction, training, threshold tuning,
and submission output generation.
"""
import os
import sys
from pathlib import Path
import polars as pl
import numpy as np

from .config import (
    DATASET_DIR, SAMPLE_DIR, OUTPUT_DIR, OUT_MATCHING, OUT_CANDIDATES,
    TRAIN_S1, TRAIN_S2, TRAIN_S3, TRAIN_GT,
    TEST_S1, TEST_S2, TEST_S3, BLOCKING_TOP_K
)
from .preprocess import preprocess_dataframe
from .blocking import run_blocking, export_candidate_pairs_tsv
from .features import compute_pairwise_features
from .evaluate import parse_ground_truth, compute_blocking_recall, compute_macro_f05
from .train import label_candidate_features, train_lightgbm_model, optimize_macro_f05_threshold, FEATURE_COLUMNS

def export_matching_results_tsv(
    scored_candidates_df: pl.DataFrame,
    threshold: float,
    all_s1_ids: list,
    output_path: str
):
    """
    Exports final entity matches to matching_results.tsv at the optimal threshold T*.
    Ensures:
      - Exactly one row per test Source 1 entity.
      - Singletons have empty matched_entity_ids.
      - No duplicate IDs.
    """
    passed = scored_candidates_df.filter(pl.col("match_prob") >= threshold)
    grouped = (
        passed
        .group_by("source1_entity_id")
        .agg(pl.col("candidate_entity_id").unique().alias("matches"))
    )

    matches_map = {
        row["source1_entity_id"]: ",".join(row["matches"])
        for row in grouped.iter_rows(named=True)
    }

    out_s1 = []
    out_matches = []
    for s1 in all_s1_ids:
        out_s1.append(s1)
        out_matches.append(matches_map.get(s1, ""))

    res_df = pl.DataFrame({
        "source1_entity_id": out_s1,
        "matched_entity_ids": out_matches
    })
    res_df.write_csv(output_path, separator="\t", quote_style="never")
    print(f"[+] matching_results.tsv written to {output_path} ({len(res_df)} rows)")

def run_experiment(
    data_dir: Path,
    is_sample: bool = True,
    val_split_ratio: float = 0.25
) -> dict:
    """
    Runs complete training, validation, threshold optimization, and inference pipeline.
    """
    print(f"\n{'='*70}")
    print(f"[*] Starting Business Entity Resolution Pipeline on {'SAMPLE' if is_sample else 'FULL'} dataset")
    print(f"{'='*70}")

    train_dir = data_dir / "train"
    test_dir = data_dir / "test"

    # 1. Preprocessing
    print("\n--- Phase 1: Data Preprocessing & Canonicalization ---")
    s1_train = preprocess_dataframe(str(train_dir / TRAIN_S1))
    s2_train = preprocess_dataframe(str(train_dir / TRAIN_S2))
    s3_train = preprocess_dataframe(str(train_dir / TRAIN_S3))
    gt_dict, all_train_s1 = parse_ground_truth(str(train_dir / TRAIN_GT))

    print(f"    Train S1: {len(s1_train)} rows | S2: {len(s2_train)} rows | S3: {len(s3_train)} rows")
    print(f"    Ground truth contains {len(all_train_s1)} entities ({sum(1 for v in gt_dict.values() if len(v) == 0)} singletons)")

    # 2. Train / Validation Split on S1 entities
    all_s1_list = sorted(list(all_train_s1))
    np.random.seed(42)
    shuffled_s1 = np.random.permutation(all_s1_list)
    val_size = int(len(shuffled_s1) * val_split_ratio)

    val_s1_ids = set(shuffled_s1[:val_size])
    train_s1_ids = set(shuffled_s1[val_size:])

    s1_tr = s1_train.filter(pl.col("entity_id").is_in(train_s1_ids))
    s1_val = s1_train.filter(pl.col("entity_id").is_in(val_s1_ids))
    gt_tr = {k: v for k, v in gt_dict.items() if k in train_s1_ids}
    gt_val = {k: v for k, v in gt_dict.items() if k in val_s1_ids}

    print(f"    Split: {len(s1_tr)} Train S1 entities | {len(s1_val)} Val S1 entities")

    # 3. High-Recall Candidate Blocking
    print("\n--- Phase 2: Candidate Blocking Engine ---")
    print("[*] Generating candidates for Training split...")
    cand_train = run_blocking(s1_tr, s2_train, s3_train, top_k=BLOCKING_TOP_K)
    print(f"    Generated {len(cand_train)} candidate pairs for {len(s1_tr)} train entities.")

    print("[*] Generating candidates for Validation split...")
    cand_val = run_blocking(s1_val, s2_train, s3_train, top_k=BLOCKING_TOP_K)
    print(f"    Generated {len(cand_val)} candidate pairs for {len(s1_val)} val entities.")

    # Audit Validation Blocking Recall
    val_cand_dict = {}
    for r in cand_val.iter_rows(named=True):
        val_cand_dict.setdefault(r["source1_entity_id"], set()).add(r["candidate_entity_id"])

    blocking_audit = compute_blocking_recall(val_cand_dict, gt_val)
    print(f"\n[+] Validation Blocking Recall: {blocking_audit['blocking_recall']*100:.2f}%")
    print(f"    Captured links: {blocking_audit['captured_links']}/{blocking_audit['total_true_links']}")
    print(f"    Avg candidates per S1: {blocking_audit['avg_candidates_per_s1']:.1f}")

    # 4. Feature Extraction
    print("\n--- Phase 3: Pairwise Feature Engineering (RapidFuzz) ---")
    s23_train = pl.concat([s2_train, s3_train], how="vertical_relaxed")

    print("[*] Extracting features for Train pairs...")
    train_feats = compute_pairwise_features(cand_train, s1_tr, s23_train)
    train_feats = label_candidate_features(train_feats, gt_tr)

    print("[*] Extracting features for Val pairs...")
    val_feats = compute_pairwise_features(cand_val, s1_val, s23_train)
    val_feats = label_candidate_features(val_feats, gt_val)

    # 5. Model Training & Threshold Optimization
    print("\n--- Phase 4: LightGBM Model Training & F0.5 Optimization ---")
    model = train_lightgbm_model(train_feats, val_feats)

    best_thresh, best_f05, best_val_metrics = optimize_macro_f05_threshold(
        model, val_feats, gt_val, val_s1_ids
    )

    # 6. Test Inference & Submission Generation
    print("\n--- Phase 5: Test Inference & Official Submission Packaging ---")
    s1_test = preprocess_dataframe(str(test_dir / TEST_S1))
    s2_test = preprocess_dataframe(str(test_dir / TEST_S2))
    s3_test = preprocess_dataframe(str(test_dir / TEST_S3))
    s23_test = pl.concat([s2_test, s3_test], how="vertical_relaxed")
    all_test_s1_ids = s1_test["entity_id"].to_list()

    print(f"    Test S1: {len(s1_test)} rows | Test S2: {len(s2_test)} rows | Test S3: {len(s3_test)} rows")
    print("[*] Blocking test set...")
    cand_test = run_blocking(s1_test, s2_test, s3_test, top_k=BLOCKING_TOP_K)
    print(f"    Generated {len(cand_test)} candidate pairs for {len(s1_test)} test entities.")

    # Export candidate_pairs.tsv
    export_candidate_pairs_tsv(cand_test, all_test_s1_ids, str(OUT_CANDIDATES))
    print(f"[+] candidate_pairs.tsv written to {OUT_CANDIDATES}")

    # Extract features for test candidates
    print("[*] Computing features for test candidates...")
    test_feats = compute_pairwise_features(cand_test, s1_test, s23_test)

    # Score test candidates
    X_test = test_feats.select(FEATURE_COLUMNS).to_numpy()
    test_probs = model.predict_proba(X_test)[:, 1]

    scored_test = test_feats.select([
        "source1_entity_id",
        "candidate_entity_id"
    ]).with_columns(pl.Series("match_prob", test_probs))

    # Export matching_results.tsv
    export_matching_results_tsv(scored_test, best_thresh, all_test_s1_ids, str(OUT_MATCHING))

    # 7. Validate with official validation script
    print("\n--- Phase 6: Running Official Validator ---")
    validator_path = Path(__file__).resolve().parents[3] / "student_resource" / "utils" / "validate_submission.py"
    val_cmd = f"python {validator_path} --matching {OUT_MATCHING} --candidate {OUT_CANDIDATES} --test-dir {test_dir}"
    print(f"    Running: {val_cmd}")
    import subprocess
    res = subprocess.run(val_cmd, shell=True, capture_output=True, text=True)
    print("    Validator output:")
    print(res.stdout)
    if res.stderr:
        print("    Validator stderr:", res.stderr)

    return {
        "blocking_recall": blocking_audit["blocking_recall"],
        "macro_f05": best_f05,
        "best_threshold": best_thresh,
        "val_metrics": best_val_metrics,
        "validator_passed": res.returncode == 0
    }

if __name__ == "__main__":
    # Test on the sample dataset first
    results = run_experiment(SAMPLE_DIR, is_sample=True)
