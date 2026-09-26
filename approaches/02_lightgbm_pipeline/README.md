# Approach 2: Hierarchical LightGBM GBDT Pipeline

This track trains gradient-boosted decision trees (**LightGBM**) over ~25–30 engineered lexical, phonetic, numeric/postal, brand-discriminative, and within-query ranking features, paired with source-partitioned margin competition.

## Core Logic

1. **Unicode Normalization & Legal Canonicalization**: Strips country-specific corporate suffixes (`llc`, `pvt ltd`, `sarl`, `sas`, etc.) while keeping regional Unicode accents intact.
2. **Dual-Source Blocking (`K = 35..40` per source)**: Generates balanced S2 and S3 candidate sets per country.
3. **25+ Pairwise + Group Features**: RapidFuzz (`wratio`, `token_set`, `token_sort`, Jaro-Winkler), transliterated comparisons, door/postal match, qualifier/unit mismatch penalties, and query-relative ranking margins.
4. **High-Capacity LightGBM + 3-Parameter Decision Rule**:
   - Retains candidate `c` for `s1` only if `P(c) >= base_thresh`, within-source `P(c) >= max_source_P - |margin_delta|`, and global `max(P) >= singleton_gate` (otherwise predicts empty set for singletons).

## Files

| File | Purpose |
| :--- | :--- |
| `test_solution_prototype.py` | Initial transliteration, ordinal/unit mismatch, and margin ranking prototype |
| `test_source_independent_margin.py` | Isolates `is_s2` margin competition so S2 matches never suppress S3 twins |
| `test_real_pipeline.py` | End-to-end 2k S1 vs 506k candidate real-data benchmark |
| `run_complete_high_performance_benchmark.py` | 3-way frozen holdout benchmark (6k S1 vs 526k pool) |
| `test_hierarchical_entity_resolution.py` | Two-stage hierarchical GBDT benchmark (10k S1 vs 533k pool) |
| `train_scaled_pipeline_50k.py` | Large-scale 50k S1 (30k train / 10k val / 10k frozen test, 1.15M candidates) run |
| `scale_training_to_100k.py` | Expands training corpus to 110k entities (~8.8M candidate pairs) |
| `train_scaled_2m_ensemble.py` | 5-fold LightGBM ensemble trainer across scaled feature caches |
| `tune_blend_and_thresholds.py` | Fast grid search over cached Parquet feature tables |

## Recorded Benchmark Results (`results/`)

| Benchmark JSON | Protocol / Scale | Macro F0.5 | Precision | Recall | Singleton Acc | Blocking Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `results/real_dataset_benchmark_results.json` | 500 val S1 vs 506,656 pool | **95.77%** | 97.63% | 91.76% | 95.83% | 98.00% |
| `results/high_performance_leakage_free_results.json` | 1,600 frozen test S1 vs 526,545 pool | **96.25%** | 97.91% | 93.32% | 86.67% | — |
| `results/hierarchical_real_benchmark_results.json` | 2,000 frozen test S1 vs 533,060 pool | **96.28%** | 97.47% | 94.40% | 93.02% | — |
| `results/scaled_benchmark_results.json` | 10,000 frozen test S1 vs 1,156,529 pool | **95.69%** | 97.45% | 92.39% | 91.59% | 98.53% |
