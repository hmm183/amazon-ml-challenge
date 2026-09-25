"""
CLI Execution Script for the Amazon ML Challenge 2026 Pipeline.
Usage:
    python run.py --sample   # Fast run on 1.4 MB sample (takes ~10 seconds)
    python run.py --full     # Full scale run on complete 2.4 GB dataset
"""
import sys
import argparse
from pathlib import Path

# Add project root to sys.path
SRC_DIR = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pipeline import run_experiment
from src.config import SAMPLE_DIR, DATASET_DIR

def main():
    parser = argparse.ArgumentParser(description="Amazon ML Challenge 2026 Entity Resolution Pipeline")
    parser.add_argument("--full", action="store_true", help="Run on the full 2.4 GB dataset")
    parser.add_argument("--sample", action="store_true", default=True, help="Run on the 1.4 MB mini-sample (default)")
    parser.add_argument("--val-split", type=float, default=0.25, help="Validation split ratio (default: 0.25)")
    args = parser.parse_args()

    if args.full:
        data_dir = DATASET_DIR
        is_sample = False
        print("[*] MODE: FULL DATASET RUN (~26.4 million records)")
    else:
        data_dir = SAMPLE_DIR
        is_sample = True
        print("[*] MODE: SAMPLE RUN (1.4 MB mini-sample)")

    results = run_experiment(data_dir, is_sample=is_sample, val_split_ratio=args.val_split)
    print("\n" + "="*60)
    print("FINAL EXPERIMENT RESULTS:")
    print(f"  Blocking Recall:     {results['blocking_recall']*100:.2f}%")
    print(f"  Macro F_0.5 Score:   {results['macro_f05']*100:.2f}%")
    print(f"  Base Threshold:      {results.get('base_threshold', results.get('best_threshold', 0.52)):.3f}")
    print(f"  Margin Delta:        {results.get('margin_delta', -0.20):.3f}")
    print(f"  Singleton Gate:      {results.get('singleton_gate', 0.60):.3f}")
    print(f"  Mean Precision:      {results['val_metrics']['mean_precision']*100:.2f}%")
    print(f"  Mean Recall:         {results['val_metrics']['mean_recall']*100:.2f}%")
    print(f"  Singleton Accuracy:  {results['val_metrics']['singleton_accuracy']*100:.2f}%")
    print(f"  Validator Status:    {'PASSED (Exit 0)' if results['validator_passed'] else 'FAILED'}")
    print("="*60)

if __name__ == "__main__":
    main()
