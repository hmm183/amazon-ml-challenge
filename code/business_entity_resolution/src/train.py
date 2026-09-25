"""
Model training and Macro-F0.5 threshold optimization module using LightGBM.
"""
from typing import Dict, List, Set, Tuple
import numpy as np
import polars as pl
import lightgbm as lgb
from .config import LGBM_PARAMS
from .evaluate import compute_macro_f05
from .features import FEATURE_COLUMNS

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
) -> lgb.LGBMClassifier:
    """
    Trains a high-capacity LightGBM classifier with early stopping.
    """
    params = LGBM_PARAMS.copy()
    if custom_params:
        params.update(custom_params)

    X_train = train_features_df.select(FEATURE_COLUMNS).to_numpy()
    y_train = train_features_df["label"].to_numpy()

    n_pos = np.sum(y_train == 1)
    n_neg = np.sum(y_train == 0)
    print(f"[*] Training LightGBM on {len(y_train):,} pairs (Pos: {n_pos:,}, Neg: {n_neg:,})")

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
        callbacks=[lgb.early_stopping(stopping_rounds=35, verbose=False)] if eval_set else None
    )

    importances = model.feature_importances_
    for col, imp in sorted(zip(FEATURE_COLUMNS, importances), key=lambda x: x[1], reverse=True)[:10]:
        print(f"    Feature {col:<20}: {imp}")

    return model

def apply_decision_boundary(
    df: pl.DataFrame,
    probs: np.ndarray,
    base_t: float,
    margin_d: float,
    s_gate: float,
    all_s1_ids: Set[str]
) -> Dict[str, Set[str]]:
    """
    Applies the mathematically optimal 3-stage decision boundary:
      1. Base probability filter: prob >= base_t
      2. Source-independent margin: prob >= (max_prob_for_source + margin_d)
      3. Singleton gate: only keep matches for an entity if max_prob >= s_gate
    """
    scored = df.select(["source1_entity_id", "candidate_entity_id", "is_s2"]).with_columns(pl.Series("prob", probs))
    max_scores = scored.group_by("source1_entity_id").agg(pl.col("prob").max().alias("max_prob"))
    s1_max = dict(zip(max_scores["source1_entity_id"], max_scores["max_prob"]))

    q = scored.filter(pl.col("prob") >= base_t)
    s_max = q.group_by(["source1_entity_id", "is_s2"]).agg(pl.col("prob").max().alias("source_max_prob"))
    q = q.join(s_max, on=["source1_entity_id", "is_s2"], how="left").filter(
        pl.col("prob") >= (pl.col("source_max_prob") + margin_d)
    )

    preds: Dict[str, Set[str]] = {}
    for r in q.iter_rows(named=True):
        s1 = r["source1_entity_id"]
        if s1_max.get(s1, 0.0) >= s_gate:
            preds.setdefault(s1, set()).add(r["candidate_entity_id"])

    for s in all_s1_ids:
        if s not in preds:
            preds[s] = set()

    return preds

def optimize_macro_f05_threshold(
    model: lgb.LGBMClassifier,
    val_features_df: pl.DataFrame,
    gt_dict: Dict[str, Set[str]],
    all_s1_ids: Set[str]
) -> Tuple[float, float, float, float, Dict]:
    """
    Simulates entity-level match predictions across base threshold, source margin,
    and singleton gate parameters to select the configuration that maximizes Macro F_0.5.
    """
    X_val = val_features_df.select(FEATURE_COLUMNS).to_numpy()
    probs = model.predict_proba(X_val)[:, 1]

    best_cfg = (0.52, -0.20, 0.60)
    best_score = -1.0
    best_metrics = {}

    print("[*] Tuning decision boundary (base_threshold x margin_delta x singleton_gate)...")
    for base_t in [0.50, 0.52, 0.55, 0.58]:
        for margin_d in [-0.20, -0.25]:
            for s_gate in [0.58, 0.60, 0.65]:
                preds = apply_decision_boundary(val_features_df, probs, base_t, margin_d, s_gate, all_s1_ids)
                metrics = compute_macro_f05(preds, gt_dict, all_s1_ids)
                score = metrics["macro_f05"]

                if score > best_score:
                    best_score = score
                    best_cfg = (base_t, margin_d, s_gate)
                    best_metrics = metrics

    bt, md, sg = best_cfg
    print(f"[+] Optimal Config: base_t={bt:.2f}, margin_d={md:.2f}, s_gate={sg:.2f} | Best Macro F_0.5: {best_score:.4f}")
    print(f"    Precision: {best_metrics['mean_precision']:.4f} | Recall: {best_metrics['mean_recall']:.4f}")
    print(f"    Singleton Accuracy: {best_metrics['singleton_accuracy']:.4f}")

    return bt, md, sg, best_score, best_metrics
