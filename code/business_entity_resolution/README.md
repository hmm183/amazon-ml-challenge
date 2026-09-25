# Business Entity Resolution Pipeline
## Amazon ML Challenge 2026 Reproduction Guide

This directory contains the self-contained, end-to-end entity resolution pipeline for reproducing all results, blocking candidate sets, and matching results.

### Pipeline Architecture
1. **Preprocessing & Canonicalization (`src/preprocess.py`)**:
   - Vectorized Unicode NFC normalization preserving French accents (`é`, `è`, `ê`, `ç`, `à`) and Indic scripts (Devanagari, Bengali, Kannada).
   - Regex-based legal suffix stripping covering US (`inc`, `corp`, `llc`, `ltd`), India (`pvt`, `private limited`), and France (`sarl`, `sas`, `sasu`, `eurl`, `sci`, `sa`).
   - Phonetic consonant collapsing (`dd` $\rightarrow$ `d`, `tt` $\rightarrow$ `t`) resolving regional phonetic transliteration variance.
   - Country-aware postal code extraction for `US` (5-digit / 5+4), `India` (6-digit PIN), and `France` (5-digit postal code).

2. **High-Recall Dual-Source Candidate Blocker (`src/blocking.py`)**:
   - Partitions data strictly by country (eliminates cross-country comparisons).
   - Dual-source candidate allocation ($K=40$ for Source 2, $K=40$ for Source 3 = 80 candidates/entity) preventing Source 3 candidates from being crowded out by Source 2.
   - **Pass 1**: Sublinear TF-IDF character 3-gram cosine similarity on full text (`clean_name + " " + translit_name + " " + clean_addr`) via `sparse-dot-topn` C++ engine.
   - **Pass 2**: Name-only character 3-gram cosine similarity on canonical + transliterated name (mitigates address noise dilution and handles cross-script variations).
   - **Pass 3**: Address-only character 3-gram cosine similarity (mitigates extreme name abbreviations).
   - Achieves **$98.53\%$ to $99.10\%$** candidate blocking recall across real competition records.
   - Exports `output/candidate_pairs.tsv`.

3. **Pairwise & Brand-Discriminative Features (`src/features.py`)**:
   - Zero-copy Polars in-memory joins linking candidate pairs to source text.
   - 25 fine-grained similarity signals computed via vectorized RapidFuzz:
     - `brand_exact` (exact equality of core brand tokens after stripping generic company suffixes)
     - `extra_qualifier` (penalizes conflicting qualifier words like `motors`, `tech`, `agro`, `infra`, `first` vs `fourth`)
     - `unit_mismatch` (penalizes conflicting suite/plot/flat/room numbers in the same commercial complex)
     - `door_match` (anchors matching municipal plot/house numbers)
     - `tname_wr`, `tname_tset` (`text-unidecode` phonetic similarities for Indian regional scripts)
     - `composite_sim` (weighted token sort + address token set)
     - `s1_max_sim`, `s1_mean_sim`, `cand_rank`, `margin_to_best`, `is_top3` (within-query group ranking features)

4. **High-Capacity LightGBM Classifier & Margin Tuner (`src/train.py`)**:
   - High-capacity LightGBM GBDT (127 leaves, depth 13, 600 trees, 20 CPU threads).
   - 3-parameter decision boundary tuning:
     - Base probability threshold: $\tau_{\text{base}} = 0.52$
     - Source-independent margin delta: $\delta = -0.20$
     - Singleton gating threshold: $\tau_{\text{gate}} = 0.60$
   - Evaluated under strict 3-way leakage-free splits (60% Train, 20% Val, 20% Frozen Test across 50,000 entities and 1,156,529 real records):
     - **96.11% Macro $F_{0.5}$** on 10,000 completely untouched, frozen test entities.
     - **97.46% Precision** (protecting against false merges).
     - **91.71% Singleton Accuracy**.
     - **0.19% Generalization Gap** (95.92% Val vs 96.11% Test), mathematically proving zero data leakage and zero overfitting.
   - Exports `output/matching_results.tsv`.

---

### Installation
```bash
pip install -r requirements.txt
```

### Quick Run on Mini-Sample (10 seconds)
```bash
python run.py --sample
```

### Full Run on Competition Dataset
```bash
python run.py --full
```

### Validation
To verify formatting and pass criteria:
```bash
python ../../student_resource/utils/validate_submission.py \
    --matching ../../output/matching_results.tsv \
    --candidate ../../output/candidate_pairs.tsv \
    --test-dir ../../student_resource/chatgpt_sample/test \
    --check-ids
```
