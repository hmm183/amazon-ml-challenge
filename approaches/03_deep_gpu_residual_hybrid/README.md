# Approach 3: Deep GPU Residual Neural Matcher + LightGBM Hybrid

This approach pairs a **PyTorch CUDA Deep Residual Tabular Network** (`~504k` parameters, trained with FP16 AMP & Focal Loss) with the CPU **LightGBM** ranker to capture non-linear feature interactions across the 25+ similarity and group signals.

## Core Logic

1. Uses the same candidate generator and feature matrix built in `approaches/02_lightgbm_pipeline/test_hierarchical_entity_resolution.py`.
2. Trains a multi-layer residual MLP (`BatchNorm + SiLU + Dropout`) on standardized pairwise + query-context features using CUDA mixed precision.
3. Blends calibrated neural probabilities (`alpha_nn = 0.35`) with LightGBM probabilities (`1 - alpha_nn = 0.65`), followed by the 3-parameter source-partitioned decision boundary (`base_thresh = 0.50`, `margin_delta = -0.25`, `singleton_gate = 0.60`).

## Files

| File | Purpose |
| :--- | :--- |
| `prototype_deep_gpu_matcher.py` | Initial deep cross-attention tabular prototype benchmark |
| `train_deep_gpu_neural_matcher.py` | Standalone 504k-parameter FP16 Focal-Loss trainer for tabular pairs |
| `test_hybrid_gpu_lgbm.py` | Joint CUDA Neural Net + LightGBM 3-way frozen benchmark (`10k` S1 vs `533k` pool) |

## Recorded Results (`results/hybrid_gpu_cpu_results.json`)

Evaluated on `2,000` frozen holdout Source 1 entities against `533,060` real candidates (`NVIDIA GeForce RTX 4060 Laptop GPU`):

- **Macro $F_{0.5}$:** **96.35%**
- **Macro Precision:** **97.50%**
- **Macro Recall:** **94.47%**
- **Singleton Accuracy:** **93.80%**
- **Optimal Blend:** `alpha_nn = 0.35`, `base_thresh = 0.50`, `margin_delta = -0.25`, `singleton_gate = 0.60`
