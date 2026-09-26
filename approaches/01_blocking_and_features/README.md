# Approach 1: Multi-Pass Blocking, Feature Engineering & Thresholding

This folder isolates the candidate generation (blocking), domain-specific pairwise feature diagnostics, and decision-boundary tuning experiments that feed all downstream rankers.

## Core Logic

1. **Country-Partitioned Multi-Pass TF-IDF Blocking**:
   - Partitions records strictly by `country` (`US`, `India`, and unseen `France` in test) to eliminate spurious cross-country pairs.
   - Separates **Source 2** and **Source 3** candidate quotas ($K$ candidates from S2 + $K$ from S3) so dense S2 clusters never crowd out S3 matches (`test_separated_blocking.py`).
   - Combines 3–4 complementary char 3-gram TF-IDF passes (full normalized+transliterated text, business-name only, address only, and phonetic passes).
2. **Discriminative & Group Features**:
   - **Brand & Qualifier Conflict Checks**: Separates legal suffixes from core brand tokens and flags conflicting qualifiers (`motors` vs `infra`) or ordinals (`first` vs `fourth`), plus suite/unit/plot mismatches (`test_discriminative_features.py`, `test_new_feature_boost.py`).
   - **Cross-Script Transliteration**: Uses `text-unidecode` to align Devanagari, Kannada, and Bengali business names with Latin queries.
   - **Within-Query Group Context**: Computes `s1_max_sim`, `s1_mean_sim`, `cand_rank`, `margin_to_best`, and `is_top3` per Source 1 query (`test_group_features.py`).
3. **3-Parameter Post-Processing Calibration**:
   - Tunes `base_thresh`, source-partitioned `margin_delta`, and `singleton_gate` on validation folds before touching the frozen test split (`experiment_advanced_thresholding.py`, `experiment_scaling_and_tuning.py`).

## Files

| Script | Role |
| :--- | :--- |
| `test_blocking_recall.py` | Measures top-K blocking recall across 2,000 real S1 entities vs. 500k+ candidate records |
| `test_separated_blocking.py` | Compares unified S2+S3 indexing against dual source-partitioned S1–S2 / S1–S3 blocking |
| `test_real_blocking.py` | Benchmarks 3-pass blocking engine on real `train_source1.tsv` partitions |
| `test_improved_blocking.py` | Evaluates 4-pass Unicode/phonetic blocking improvements |
| `test_discriminative_features.py` | Unit diagnostics for core brand extraction and qualifier conflict rules |
| `test_new_feature_boost.py` | Evaluates space-collapsed partial ratios (`housefood` vs `house food`) and token overlap |
| `test_group_features.py` | Benchmarks query-level learning-to-rank context features |
| `experiment_advanced_thresholding.py` | Validation-set grid search over decision boundaries with frozen test evaluation |
| `experiment_scaling_and_tuning.py` | Early 3-way (60/20/20) LightGBM feature + margin tuning harness |

## Key Findings

- **Dual-Source Blocking Recall:** Achieved **98.00%–99.10%** recall across 500k–1.15M real candidate records (vs. 100.00% on smaller sub-pools).
- **Root Cause Mitigations:** Transliteration resolved Indian regional-script misses, while unit/qualifier mismatch flags eliminated false merges inside shared commercial complexes.
