# Approach 4: Multilingual Cross-Encoder (`XLM-RoBERTa-base`) + LightGBM Blend

This approach introduces deep semantic sequence-pair modeling using **`FacebookAI/xlm-roberta-base`** (270M parameters) over raw multilingual business names, addresses, and countries, ensembled with the 255-leaf LightGBM baseline.

## Core Logic

1. **Sequence Pair Formatting**:
   ```text
   [NAME] {s1_name} [ADDR] {s1_addr} [COUNTRY] {s1_country} </s></s> [NAME] {c_name} [ADDR] {c_addr} [COUNTRY] {c_country}
   ```
   Captures multilingual equivalences (`Pvt` vs `Private`, French diacritics, transliterated Indian addresses, word reordering) without manual string rules.
2. **Hard-Negative Mining & AMP Fine-Tuning**: Trained on ~222,000 balanced positive/hard-negative pairs using AdamW (`lr = 2.5e-5`), linear warmup, cosine schedule, and FP16 AMP for 3 epochs (`best_epoch = 2`).
3. **Calibrated Probability Blend**: Blends cross-encoder scores (`alpha = 0.35`) with LightGBM (`0.65`), using `base_thresh = 0.55`, `delta = -0.25`, and `singleton_gate = 0.64`.

## Files

| File | Purpose |
| :--- | :--- |
| `train_xlm_roberta_matcher.py` | Hard-negative mining, FP16 XLM-R fine-tuning, and LightGBM blend evaluation |

## Recorded Results (`results/`)

From `results/xlm_roberta_final_test_results.json` (`2,000` frozen test entities):

| Model Configuration | Macro F0.5 | Precision | Recall | Singleton Acc |
| :--- | :---: | :---: | :---: | :---: |
| Pure LightGBM Baseline | 96.10% | 97.49% | 93.90% | 90.65% |
| **XLM-R + LightGBM Blend (`alpha = 0.35`)** | **97.82%** | **98.95%** | **95.32%** | **98.13%** |

- Net gain over pure LightGBM: **+1.72% Macro $F_{0.5}$** and **+7.48% Singleton Accuracy** (`xlm_roberta_checkpoint_info.json` val Macro $F_{0.5}$: **97.50%**, noting standalone raw uncalibrated XLM-R before LightGBM blending scored `46.91%` at the fixed gate threshold).
