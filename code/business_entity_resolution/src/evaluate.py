"""
Evaluation metrics strictly implementing the Amazon ML Challenge 2026 scoring rules:
Macro-averaged F_0.5 per Source 1 entity, plus blocking recall auditing.
"""
from typing import Dict, List, Set, Tuple
import numpy as np
import polars as pl

def parse_ground_truth(gt_path_or_df) -> Tuple[Dict[str, Set[str]], Set[str]]:
    """
    Parses train_ground_truth.tsv into a dictionary: {s1_id: set_of_matched_ids}
    and returns (gt_dict, all_s1_ids).
    Singletons will have an empty set.
    """
    if isinstance(gt_path_or_df, str):
        df = pl.read_csv(gt_path_or_df, separator="\t")
    else:
        df = gt_path_or_df

    gt_dict = {}
    all_s1 = set()

    for row in df.iter_rows(named=True):
        s1 = row["source1_entity_id"]
        all_s1.add(s1)
        raw_m = row["matched_entity_ids"]
        if raw_m is None or raw_m == "" or (isinstance(raw_m, float) and np.isnan(raw_m)):
            gt_dict[s1] = set()
        else:
            ids = {x.strip() for x in str(raw_m).split(",") if x.strip()}
            gt_dict[s1] = ids

    return gt_dict, all_s1

def compute_blocking_recall(
    candidates_dict: Dict[str, Set[str]],
    gt_dict: Dict[str, Set[str]]
) -> Dict[str, float]:
    """
    Calculates candidate blocking recall: what fraction of true ground-truth matches
    were successfully captured in the candidate set.
    """
    total_true_links = 0
    captured_links = 0
    candidate_counts = []

    for s1, true_matches in gt_dict.items():
        total_true_links += len(true_matches)
        cands = candidates_dict.get(s1, set())
        candidate_counts.append(len(cands))
        if true_matches:
            captured_links += len(true_matches & cands)

    recall = captured_links / total_true_links if total_true_links > 0 else 1.0
    avg_cands = float(np.mean(candidate_counts)) if candidate_counts else 0.0

    return {
        "blocking_recall": recall,
        "total_true_links": total_true_links,
        "captured_links": captured_links,
        "avg_candidates_per_s1": avg_cands,
        "max_candidates_per_s1": max(candidate_counts) if candidate_counts else 0
    }

def compute_macro_f05(
    predictions_dict: Dict[str, Set[str]],
    gt_dict: Dict[str, Set[str]],
    all_s1_ids: Set[str] = None
) -> Dict[str, float]:
    """
    Computes official macro-averaged F_0.5 score across all Source 1 entities.
    F_0.5 = (1.25 * P * R) / (0.25 * P + R)
    """
    if all_s1_ids is None:
        all_s1_ids = set(gt_dict.keys())

    f05_scores = []
    precisions = []
    recalls = []
    singleton_scores = []
    non_singleton_scores = []

    for s1 in all_s1_ids:
        preds = predictions_dict.get(s1, set())
        trues = gt_dict.get(s1, set())

        # Singleton case (0 true matches)
        if len(trues) == 0:
            if len(preds) == 0:
                score = 1.0
            else:
                score = 0.0
            singleton_scores.append(score)
            f05_scores.append(score)
            continue

        # Non-singleton case
        if len(preds) == 0:
            score = 0.0
            prec = 0.0
            rec = 0.0
        else:
            tp = len(preds & trues)
            prec = tp / len(preds)
            rec = tp / len(trues)

            denom = (0.25 * prec + rec)
            if denom == 0:
                score = 0.0
            else:
                score = (1.25 * prec * rec) / denom

        precisions.append(prec)
        recalls.append(rec)
        non_singleton_scores.append(score)
        f05_scores.append(score)

    macro_f05 = float(np.mean(f05_scores)) if f05_scores else 0.0
    mean_prec = float(np.mean(precisions)) if precisions else 0.0
    mean_rec = float(np.mean(recalls)) if recalls else 0.0
    singleton_acc = float(np.mean(singleton_scores)) if singleton_scores else 1.0
    non_singleton_f05 = float(np.mean(non_singleton_scores)) if non_singleton_scores else 0.0

    return {
        "macro_f05": macro_f05,
        "mean_precision": mean_prec,
        "mean_recall": mean_rec,
        "singleton_accuracy": singleton_acc,
        "non_singleton_f05": non_singleton_f05,
        "evaluated_entities": len(all_s1_ids)
    }
