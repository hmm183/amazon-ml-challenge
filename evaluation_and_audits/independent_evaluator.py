"""
independent_evaluator.py
A 100% independent evaluation script implementing the official competition metric from scratch.
DOES NOT import or rely on any repository evaluation code.
Strictly implements the Macro F_0.5 metric:
  Precision = TP / |predicted|
  Recall = TP / |true|
  F_0.5 = (1.25 * Precision * Recall) / (0.25 * Precision + Recall)
Singleton rule:
  If |true| == 0:
      |predicted| == 0 -> F_0.5 = 1.0
      |predicted| > 0  -> F_0.5 = 0.0
Macro F_0.5 = arithmetic mean of F_0.5 over all Source 1 entities in evaluation set.
"""
import sys
from typing import Dict, Set

def evaluate_entity_resolution_independent(
    ground_truth_path: str,
    predictions_path: str,
    target_s1_subset: Set[str] = None
) -> dict:
    # 1. Parse Ground Truth
    gt_map: Dict[str, Set[str]] = {}
    with open(ground_truth_path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split("\t")
        assert len(header) >= 2, f"Invalid ground truth header: {header}"
        for line in f:
            if not line.strip():
                continue
            parts = line.rstrip("\r\n").split("\t")
            s1_id = parts[0].strip()
            if target_s1_subset is not None and s1_id not in target_s1_subset:
                continue
            if len(parts) > 1 and parts[1].strip():
                ids = {x.strip() for x in parts[1].split(",") if x.strip()}
            else:
                ids = set()
            gt_map[s1_id] = ids

    # 2. Parse Predictions
    pred_map: Dict[str, Set[str]] = {}
    with open(predictions_path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split("\t")
        assert len(header) >= 2, f"Invalid predictions header: {header}"
        for line in f:
            if not line.strip():
                continue
            parts = line.rstrip("\r\n").split("\t")
            s1_id = parts[0].strip()
            if target_s1_subset is not None and s1_id not in target_s1_subset:
                continue
            if len(parts) > 1 and parts[1].strip():
                # Clean any quotes if present
                clean_raw = parts[1].replace('"', '').replace("'", "").strip()
                ids = {x.strip() for x in clean_raw.split(",") if x.strip()}
            else:
                ids = set()
            pred_map[s1_id] = ids

    # Ensure all target entities are evaluated
    all_s1 = set(gt_map.keys())
    
    n_entities = len(all_s1)
    n_singletons = 0
    correct_singletons = 0
    total_true_links = 0
    total_pred_links = 0
    total_correct_links = 0
    
    f05_scores = []
    precision_scores = []
    recall_scores = []

    for s1 in sorted(list(all_s1)):
        true_set = gt_map[s1]
        pred_set = pred_map.get(s1, set())
        
        n_true = len(true_set)
        n_pred = len(pred_set)
        
        total_true_links += n_true
        total_pred_links += n_pred
        
        # Singleton logic
        if n_true == 0:
            n_singletons += 1
            if n_pred == 0:
                f05 = 1.0
                prec = 1.0
                rec = 1.0
                correct_singletons += 1
            else:
                f05 = 0.0
                prec = 0.0
                rec = 1.0 # 0 true links, none missed, but precision is 0
            f05_scores.append(f05)
            precision_scores.append(prec)
            recall_scores.append(rec)
            continue
            
        # Non-singleton logic
        if n_pred == 0:
            f05_scores.append(0.0)
            precision_scores.append(0.0)
            recall_scores.append(0.0)
            continue
            
        # Compute overlap
        tp = len(true_set & pred_set)
        total_correct_links += tp
        
        prec = tp / n_pred
        rec = tp / n_true
        
        denom = 0.25 * prec + rec
        if denom == 0:
            f05 = 0.0
        else:
            f05 = (1.25 * prec * rec) / denom
            
        f05_scores.append(f05)
        precision_scores.append(prec)
        recall_scores.append(rec)

    macro_f05 = sum(f05_scores) / n_entities if n_entities > 0 else 0.0
    macro_prec = sum(precision_scores) / n_entities if n_entities > 0 else 0.0
    macro_rec = sum(recall_scores) / n_entities if n_entities > 0 else 0.0
    singleton_acc = correct_singletons / n_singletons if n_singletons > 0 else 1.0
    singleton_pct = (n_singletons / n_entities) * 100 if n_entities > 0 else 0.0

    return {
        "n_entities": n_entities,
        "n_singletons": n_singletons,
        "singleton_pct": singleton_pct,
        "singleton_accuracy": singleton_acc,
        "total_true_links": total_true_links,
        "total_predicted_links": total_pred_links,
        "total_correct_links": total_correct_links,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f05": macro_f05
    }

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python independent_evaluator.py <ground_truth.tsv> <predictions.tsv>")
        sys.exit(1)
    res = evaluate_entity_resolution_independent(sys.argv[1], sys.argv[2])
    print("Independent Evaluator Results:")
    for k, v in res.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")
