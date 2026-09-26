# Amazon ML Challenge 2026 — Multilingual Business Entity Resolution

End-to-end **Entity Resolution (ER)** solution matching millions of noisy commercial business records (`business_name`, `business_address`, `country`) across **Source 1**, **Source 2**, and **Source 3**, supporting English (`US`), Indian scripts/transliterations (`India`), and zero-shot unseen test records (`France`).

---

## Approach Comparison & Benchmark Results

All evaluations use the official competition metric (**Macro $F_{0.5}$** with strict singleton empty-set accuracy) verified by the standalone [independent_evaluator.py](evaluation_and_audits/independent_evaluator.py).

| Track / Approach | Logic Summary | Eval Dataset & Protocol | Macro F0.5 | Precision | Recall | Singleton Acc | Details |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Blocking & Feature Engineering** | Country-partitioned dual-source char 3-gram TF-IDF (`K=35..40`), `text-unidecode`, brand qualifiers, unit mismatch, query group ranks | 500k–1.15M real candidates | — | — | **98.53%–99.10%** *(Blocking)* | — | [approaches/01_blocking_and_features](approaches/01_blocking_and_features/README.md) |
| **2. LightGBM Pipeline** | 25+ pairwise & group features + 255-leaf GBDT + 3-param source-partitioned margin gate | 2k frozen test S1 vs 533k pool | **96.28%** | 97.47% | 94.40% | 93.02% | [approaches/02_lightgbm_pipeline](approaches/02_lightgbm_pipeline/README.md) |
| **2b. Scaled LightGBM (50k S1)** | Scaled 3-way frozen split (`30k` train / `10k` val / `10k` test vs 1.15M pool) | 10k frozen test S1 vs 1.15M pool | **95.69%** | 97.45% | 92.39% | 91.59% | [approaches/02_lightgbm_pipeline](approaches/02_lightgbm_pipeline/README.md) |
| **3. Deep GPU Residual + LightGBM** | 504k-param PyTorch CUDA FP16 Residual Net blend (`alpha_nn=0.35`) + LightGBM (`0.65`) | 2k frozen test S1 vs 533k pool | **96.35%** | 97.50% | 94.47% | 93.80% | [approaches/03_deep_gpu_residual_hybrid](approaches/03_deep_gpu_residual_hybrid/README.md) |
| **4. XLM-RoBERTa + LightGBM Blend** | Fine-tuned `FacebookAI/xlm-roberta-base` cross-encoder on raw text pairs + LightGBM (`alpha=0.35`) | 2k frozen test S1 *(best verified blend)* | **97.82%** | **98.95%** | **95.32%** | **98.13%** | [approaches/04_xlm_roberta_cross_encoder](approaches/04_xlm_roberta_cross_encoder/README.md) |
| **5. mDeBERTa-v3 Full-Scale** | Disentangled `mdeberta-v3-base` (`MAX_SEQ_LEN=192`) with stratified hard negatives & `<3.5 GB` RAM chunked streaming | Entity-disjoint & 2.2M chunked stream | — | — | — | — | [approaches/05_mdeberta_v3_cross_encoder](approaches/05_mdeberta_v3_cross_encoder/README.md) |

---

## Repository Structure

```text
amazon-ml-challenge/
├── approaches/
│   ├── 01_blocking_and_features/       # TF-IDF dual blocking, brand/unit features & threshold grid search
│   ├── 02_lightgbm_pipeline/           # GBDT prototypes, scaled 50k/100k pipelines & results/*.json
│   ├── 03_deep_gpu_residual_hybrid/    # PyTorch CUDA residual matcher + LightGBM blend & results/
│   ├── 04_xlm_roberta_cross_encoder/   # XLM-RoBERTa-base cross-encoder + blend results/
│   └── 05_mdeberta_v3_cross_encoder/   # Memory-safe full-scale mDeBERTa-v3 training pipeline
├── code/business_entity_resolution/    # Packaged canonical LightGBM reproduction module (run.py)
├── submission_and_inference/           # Official TSV submission generators (v1–v3, mDeBERTa) & France check
├── evaluation_and_audits/              # Clean-room Macro F0.5 evaluator, dataset audit, multi-seed CI & error tools
├── docs/                               # System guide, final report, video notes & problem statement PDF
├── student_resource/                   # Challenge spec, submission template & official validate_submission.py
└── output/                             # Output TSV destination (gitignored)
```

---

## Dataset Summary

From [evaluation_and_audits/results/dataset_audit_results.json](evaluation_and_audits/results/dataset_audit_results.json):
- **Training (`US`, `India`):** `2,206,821` S1, `5,034,616` S2, `5,285,603` S3 rows (`7,638,365` ground-truth links, `5.58%` singletons).
- **Test (`US`, `India`, unseen `France`):** `1,732,544` S1, `4,887,273` S2, `5,082,316` S3 rows.

> Raw 2.4 GB `.tsv` competition files go under `student_resource/dataset/` (gitignored).

---

## Quickstart

1. Install dependencies from the canonical package:
   ```bash
   pip install -r code/business_entity_resolution/requirements.txt
   ```
2. Audit dataset statistics (once competition `.tsv` files are placed in `student_resource/dataset/`):
   ```bash
   python evaluation_and_audits/audit_dataset.py
   ```
3. Run the packaged pipeline or benchmark a specific approach:
   ```bash
   python code/business_entity_resolution/run.py --full
   # or
   python approaches/02_lightgbm_pipeline/test_hierarchical_entity_resolution.py
   ```
4. Generate and validate submission TSVs:
   ```bash
   python submission_and_inference/generate_full_submission_v3.py
   python student_resource/utils/validate_submission.py \
       --matching output/matching_results.tsv \
       --candidate output/candidate_pairs.tsv \
       --test-dir student_resource/dataset/test \
       --check-ids
   ```

---

## Documentation

- [docs/FINAL_EXPERIMENT_AND_SYSTEM_REPORT.md](docs/FINAL_EXPERIMENT_AND_SYSTEM_REPORT.md) — Engineering progression, ablation numbers, and system retrospective
- [docs/DATASET_AND_SYSTEM_GUIDE.md](docs/DATASET_AND_SYSTEM_GUIDE.md) — Schema breakdown, noise taxonomy, and 2-stage architecture
- [code/business_entity_resolution/README.md](code/business_entity_resolution/README.md) — Modular production package documentation
