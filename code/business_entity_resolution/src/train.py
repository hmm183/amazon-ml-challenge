"""
Model training and Macro-F0.5 threshold optimization module using LightGBM.
"""
from typing import Dict, List, Set, Tuple
import numpy as np
import polars as pl
import lightgbm as lgb
from .config import LGBM_PARAMS
from .evaluate import compute_macro_f05

FEATURE_COLUMNS = [
    "blocking_score",
    "name_wratio",
    "name_token_sort",
    "name_token_set",
    "addr_wratio",
    "addr_token_set",
    "name_jaccard",
    "addr_jaccard",
    "digit_overlap",
    "exact_name",
    "first_token_match",
    "postal_match",
    "name_len_diff",
    "name_substring",
    "common_tokens",
    "prefix_ratio",
    "addr_first_match",
    "composite_sim",
    "is_source2"
]

def label_candidate_features(
    feature_df: pl.DataFrame,
    gt_dict: Dict[str, Set[str]]
) -> pl.DataFrame:
    """
    Labels each candidate pair as 1 (true match) or 0 (false match) using ground truth.
    """
    labels = []
    for row in feature_df.iter_rows(named=True):
        s1 = row["source1_entity_id"]
        cand = row["candidate_entity_id"]
        true_matches = gt_dict.get(s1, set())
        labels.append(1 if cand in true_matches else 0)

    return feature_df.with_columns(pl.Series("label", labels, dtype=pl.Int32))

def train_lightgbm_model(
    train_features_df: pl.DataFrame,
    val_features_df: pl.DataFrame = None,
    custom_params: dict = None
) -> Tuple[lgb.LGBMClassifier, List[float]]:
    """
    Trains a LightGBM classifier with class weights to emphasize precision.
    """
    params = LGBM_PARAMS.copy()
    if custom_params:
        params.update(custom_params)

    X_train = train_features_df.select(FEATURE_COLUMNS).to_numpy()
    y_train = train_features_df["label"].to_numpy()

    # Calculate negative/positive ratio
    n_pos = np.sum(y_train == 1)
    n_neg = np.sum(y_train == 0)
    print(f"[*] Training LightGBM on {len(y_train)} pairs (Pos: {n_pos}, Neg: {n_neg})")

    model = lgb.LGBMClassifier(**params)

    eval_set = None
    if val_features_df is not None and len(val_features_df) > 0:
        X_val = val_features_df.select(FEATURE_COLUMNS).to_numpy()
        y_val = val_features_df["label"].to_numpy()
        eval_set = [(X_val, y_val)]

    model.fit(
        X_train,
        y_train,
        eval_set=eval_set,
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)] if eval_set else None
    )

    importances = model.feature_importances_
    for col, imp in sorted(zip(FEATURE_COLUMNS, importances), key=lambda x: x[1], reverse=True):
        print(f"    Feature {col:<20}: {imp}")

    return model

def optimize_macro_f05_threshold(
    model: lgb.LGBMClassifier,
    val_features_df: pl.DataFrame,
    gt_dict: Dict[str, Set[str]],
    all_s1_ids: Set[str],
    threshold_range: np.ndarray = np.linspace(0.20, 0.85, 66)
) -> Tuple[float, float, Dict]:
    """
    Simulates entity-level match predictions across a grid of probability thresholds
    and selects the exact threshold T* that maximizes Macro F_0.5.
    """
    X_val = val_features_df.select(FEATURE_COLUMNS).to_numpy()
    probs = model.predict_proba(X_val)[:, 1]

    scored_df = val_features_df.select([
        "source1_entity_id",
        "candidate_entity_id"
    ]).with_columns(pl.Series("prob", probs))

    best_thresh = 0.50
    best_score = -1.0
    best_metrics = {}

    print("[*] Tuning threshold for Macro F_0.5...")
    for thresh in threshold_range:
        # Filter candidate pairs exceeding threshold
        passed = scored_df.filter(pl.col("prob") >= thresh)
        grouped = (
            passed
            .group_by("source1_entity_id")
            .agg(pl.col("candidate_entity_id").unique().alias("preds"))
        )

        pred_dict = {
            r["source1_entity_id"]: set(r["preds"])
            for r in grouped.iter_rows(named=True)
        }

        metrics = compute_macro_f05(pred_dict, gt_dict, all_s1_ids)
        score = metrics["macro_f05"]

        if score > best_score:
            best_score = score
            best_thresh = float(thresh)
            best_metrics = metrics

    print(f"[+] Optimal Threshold: {best_thresh:.3f} | Best Macro F_0.5: {best_score:.4f}")
    print(f"    Precision: {best_metrics['mean_precision']:.4f} | Recall: {best_metrics['mean_recall']:.4f}")
    print(f"    Singleton Accuracy: {best_metrics['singleton_accuracy']:.4f}")

    return best_thresh, best_score, best_metrics
