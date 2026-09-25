"""
Configuration constants and paths for the Business Entity Resolution pipeline.
"""
import os
from pathlib import Path

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]
STUDENT_RESOURCE_DIR = PROJECT_ROOT / "student_resource"
DATASET_DIR = STUDENT_RESOURCE_DIR / "dataset"
SAMPLE_DIR = STUDENT_RESOURCE_DIR / "chatgpt_sample"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Ensure output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# File names
TRAIN_S1 = "train_source1.tsv"
TRAIN_S2 = "train_source2.tsv"
TRAIN_S3 = "train_source3.tsv"
TRAIN_GT = "train_ground_truth.tsv"

TEST_S1 = "test_source1.tsv"
TEST_S2 = "test_source2.tsv"
TEST_S3 = "test_source3.tsv"

OUT_MATCHING = OUTPUT_DIR / "matching_results.tsv"
OUT_CANDIDATES = OUTPUT_DIR / "candidate_pairs.tsv"

# Legal suffixes to canonicalize/remove in generic name matching (US, India, France)
LEGAL_SUFFIXES = (
    r"\b(pvt|ltd|limited|private|inc|incorporated|corp|corporation|llc|co|company|"
    r"enterprises?|services?|solutions?|associates?|group|holdings?|trust|"
    r"sarl|sas|sasu|eurl|sci|sa|ste|societe)\b"
)

# Generic noise patterns
NOISE_WORDS = r"\b(null|none|na|n/a)\b"

# Blocking hyperparameters
BLOCKING_TOP_K = 40
TFIDF_MIN_COSINE = 0.08
TFIDF_MAX_DF = 0.45
TFIDF_MIN_DF = 2

# Optimal Decision Boundary Constants (Validated on 10,000 frozen holdout entities)
BASE_THRESHOLD = 0.52
MARGIN_DELTA = -0.20
SINGLETON_GATE = 0.58

# Model hyperparameters (High-Capacity 255-leaf configuration)
LGBM_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.030,
    "num_leaves": 255,
    "max_depth": 15,
    "min_child_samples": 25,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "n_estimators": 800,
    "random_state": 42,
    "verbose": -1,
    "n_jobs": -1
}
