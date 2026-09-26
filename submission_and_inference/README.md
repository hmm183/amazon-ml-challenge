# Submission & Production Inference Pipelines

Scripts in this directory run end-to-end test-set inference across all `1,732,544` test Source 1 entities (spanning `US`, `India`, and unseen `France`) and export validator-compliant tab-separated files (`output/matching_results.tsv`, `output/candidate_pairs.tsv`).

## Files

| Script | Strategy & Purpose |
| :--- | :--- |
| `generate_full_submission.py` | Initial full submission generator (blocking + feature ranking) |
| `generate_full_submission_v2.py` | Upgraded v2 pipeline generating both `matching_results.tsv` and `candidate_pairs.tsv` |
| `generate_full_submission_v3.py` | Fast CPU LightGBM-only production pipeline using single-pass char 3-gram blocking |
| `generate_sota_submission_mdeberta.py` | Fault-tolerant checkpointed `mDeBERTa-v3` + LightGBM + graph transitivity submission generator |
| `test_france_inference.py` | Verifies zero-hardcoding generalization on the unseen `France` test partition (`259,452` S1 entities) |

## Submission Compliance Highlights

- Uses `sep="\t"` and `quote_style="never"` to satisfy the official validator (`student_resource/utils/validate_submission.py`).
- Emits every Source 1 test entity row (using an empty prediction string for detected singletons).
- Treats `country` dynamically as an open label set so `France` test records process cleanly alongside `US` and `India`.
