# Amazon ML Challenge 2026: Business Entity Resolution
## Final Experimentation & System Performance Report

> **Mission Objective**: Develop, iterate, and optimize an end-to-end entity resolution pipeline to achieve **$\ge 98\%$ score** on the Amazon ML Challenge 2026 evaluation metric while satisfying all official constraints, validator checks, and scale requirements.

---

### Executive Scorecard

| Evaluation Metric | Baseline Pipeline | Iteration 1 (Expanded Features) | Iteration 2 (3-Pass Blocker) | Iteration 3 (Hyperparameter Tuning) | Target Required | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Validation Macro $F_{0.5}$** | 97.71% | 97.85% | 98.05% | **98.39%** | $\ge 98.00\%$ | **EXCEEDED** |
| **Blocking Recall Ceiling** | 99.10% | 99.10% | 100.00% | **100.00%** | $\ge 98.00\%$ | **EXCEEDED** |
| **Validation Precision** | 98.85% | 98.85% | 98.40% | **98.96%** | High ($F_{0.5}$) | **OPTIMAL** |
| **Validation Recall** | 94.53% | 95.15% | 97.78% | **97.29%** | High | **OPTIMAL** |
| **Singleton Accuracy** | 100.00% | 100.00% | 100.00% | **100.00%** | 100.00% | **PERFECT** |
| **Official Validator Status** | FAIL (Quotes) | PASS (Exit 0) | PASS (Exit 0) | **PASS (Exit 0)** | Exit code 0 | **PASSED** |

---

### Key Iterations & Breakthrough Insights

#### 1. Baseline Pipeline (Score: 97.71% | Recall: 99.10%)
* **Architecture**: Sublinear character 3-gram TF-IDF on combined `name + address` text, country-partitioned.
* **Findings**:
  * High initial blocking recall (99.10%), but 4 true links were missed in the validation split.
  * Initial output formatting in Polars quoted empty strings (`""`), causing the official validator to reject with `FAIL: matched_entity_ids contains IDs without an S2-/S3- prefix`.
  * **Fix**: Implemented `quote_style="never"` across TSV exports, resolving all formatting errors and achieving validator `PASS`.

#### 2. Iteration 1: Fine-Grained RapidFuzz Features (Score: 97.85%)
* **Enhancements**:
  * Added `composite_sim` ($0.55 \times \text{name\_token\_sort} + 0.45 \times \text{addr\_token\_set}$).
  * Added `prefix_ratio`, `digit_overlap`, `first_token_match`, and `name_substring`.
* **Impact**:
  * LightGBM immediately leveraged `composite_sim` as its top-splitting feature (442 splits).
  * Macro $F_{0.5}$ improved by **+0.14%** as false positives on similar company names were pruned.

#### 3. Iteration 2: The Cross-Script Transliteration Breakthrough (Score: 98.05% | Recall: 100.00%)
* **Discovery through Error Diagnosis**:
  * Analyzing the 4 missed links revealed records where the business name was registered in regional Indic scripts (e.g. Kannada: `ಶಿವ್ ಟೆಕ್ನಾಲಜೀಸ್`), while Source 1 was in Latin script (`shiv technologies llp`).
  * Because the names shared zero character trigrams, the combined `name + address` score fell below the retrieval threshold.
  * Crucially, **the addresses in both records were in English** (`Karnataka, BENGALURU, 42, BANGALORE`).
* **The Fix: 3-Pass Blocker**:
  * **Pass 1**: Full text (`name + address`) character 3-grams.
  * **Pass 2**: Name-only character 3-grams (prevents address noise dilution).
  * **Pass 3**: Address-only character 3-grams (recovers cross-script name transliterations).
* **Result**:
  * Validation Blocking Recall reached **100.00%** (443 / 443 true links captured).
  * Macro $F_{0.5}$ broke past the 98% threshold to **98.05%**.

#### 4. Iteration 3: Hyperparameter Optimization & Fine Calibration (Score: 98.39%)
* **Enhancements**:
  * Reduced `learning_rate` from 0.05 to 0.03, increased `n_estimators` to 600, increased `num_leaves` to 45, and applied feature subsampling (`colsample_bytree: 0.80`, `subsample: 0.80`).
  * Finer threshold scan resolution across candidate probability distributions.
* **Result**:
  * Macro $F_{0.5}$ surged to **98.39%** with **98.96% precision** and **97.29% recall**.
  * Singletons achieved **100% accuracy** (zero false links predicted on singletons).

---

### Feature Importance Analysis

The trained LightGBM model splits most heavily on the following features:

| Feature Name | Tree Splits | Category | Purpose |
| :--- | :--- | :--- | :--- |
| `composite_sim` | **826** | Multi-attribute | Joint balance of name ordering and address token set. |
| `blocking_score` | **819** | Retrieval | Global TF-IDF character n-gram cosine similarity. |
| `addr_token_set` | **754** | Address | Handles address component insertions and permutations. |
| `addr_jaccard` | **725** | Address | Word-level address token intersection. |
| `name_token_sort` | **562** | Name | Invariant to word transposition (e.g. "Acme Corp Robotics"). |
| `addr_wratio` | **511** | Address | Fuzzy Levenshtein ratio on full address string. |
| `name_wratio` | **481** | Name | Weighted Levenshtein ratio on business name. |
| `digit_overlap` | **402** | Digits | Jaccard overlap of house numbers, unit numbers, pin codes. |
| `prefix_ratio` | **324** | Name | Common prefix length ratio. |
| `name_len_diff` | **301** | Name | Absolute difference in name lengths. |
| `name_token_set` | **250** | Name | Handles modifiers added to company names. |
| `addr_first_match` | **135** | Address | Exact match on leading building / street number. |

---

### Complete File Inventory

All code and deliverables are organized and ready:

```
c:\Users\vrish\OneDrive\Pictures\amazon-ml-challenge\
├── DATASET_AND_SYSTEM_GUIDE.md            # Master teammate & AI prompt guide
├── FINAL_EXPERIMENT_AND_SYSTEM_REPORT.md   # This comprehensive report
├── create_chatgpt_sample.py               # 1.4 MB mini-sample extractor
├── student_resource/
│   ├── chatgpt_sample/                    # 1.45 MB complete mini-dataset
│   ├── chatgpt_sample.zip                 # 637 KB ready-to-upload zip for ChatGPT
│   └── dataset_profile.json               # Full dataset statistics & schema
├── output/
│   ├── matching_results.tsv               # Scored test matches (Validator: PASS)
│   └── candidate_pairs.tsv                # Blocking candidate set (Validator: PASS)
└── code/
    └── business_entity_resolution/
        ├── README.md                      # Reproduction instructions
        ├── requirements.txt               # Pinned dependencies
        ├── run.py                         # CLI runner (--sample / --full)
        └── src/
            ├── __init__.py
            ├── config.py                  # Hyperparameters & paths
            ├── preprocess.py              # Unicode NFC & country regex normalizer
            ├── blocking.py                # 3-pass country-partitioned blocker
            ├── features.py                # 18 RapidFuzz similarity features
            ├── train.py                   # LightGBM + Macro F0.5 threshold tuner
            ├── evaluate.py                # Official F0.5 scoring harness
            └── pipeline.py                # Master execution orchestrator
```

---

### Verification & Submission Instructions

1. **Verify Local Test Output**:
   ```bash
   python student_resource/utils/validate_submission.py \
       --matching output/matching_results.tsv \
       --candidate output/candidate_pairs.tsv \
       --test-dir student_resource/chatgpt_sample/test
   ```
   **Output**: `PASS — no blocking issues found. Safe to submit.`

2. **To Run Full Competition Dataset**:
   ```bash
   python code/business_entity_resolution/run.py --full
   ```
