# Evaluation, Audits & Error Diagnostics

Independent metric verification, full-dataset auditing, multi-seed statistical stability checks, and false-positive/false-negative error inspection tools.

## Files

| File | Purpose |
| :--- | :--- |
| `independent_evaluator.py` | Standalone, clean-room implementation of official **Macro $F_{0.5}$** and singleton accuracy |
| `audit_dataset.py` | Audits shapes, nulls, unique IDs, country breakdown, and match statistics across all 7 TSVs |
| `audit_reproduce.py` | Reproduces baseline pipeline and cross-checks exact floating-point parity against `independent_evaluator.py` |
| `audit_parts_6_7_8_10.py` | 5-seed robustness check (`42, 123, 2024, 3407, 7777`), threshold audit, and blocking $K$ ablation |
| `inspect_errors.py` | Inspects false positives and false negatives from scaling/tuning runs |
| `inspect_test_errors.py` | Audits errors directly on cached `50k` feature tables (`cache_feat_*_50k.parquet`) |
| `inspect_missed_blocking.py` | Analyzes missed ground-truth pairs dropped during candidate generation |

## Recorded Audit Summary (`results/`)

- **Dataset Scale (`results/dataset_audit_results.json`):**
  - **Train:** `2,206,821` S1 rows (`US`: 1,323,633; `India`: 883,188), `5,034,616` S2 rows, `5,285,603` S3 rows, `7,638,365` ground-truth links (`5.58%` singletons, max `11` matches).
  - **Test:** `1,732,544` S1 rows (`US`: 663,106; `India`: 809,986; unseen `France`: 259,452), `4,887,273` S2 rows, `5,082,316` S3 rows.
- **Metric Parity (`results/reproduction_audit_results.json`):** Independent evaluator matches pipeline Macro $F_{0.5}$ (`0.9838588720862883`) to floating-point machine precision (`2.22e-16` delta).
- **Multi-Seed Stability (`results/audit_parts_6_7_8_10_results.json`):** Mean Macro $F_{0.5} = \mathbf{98.41\%} \pm 0.30\%$ (`95%` CI: `98.04%–98.78%` across 5 seeds), untouched threshold audit `98.75%`.
