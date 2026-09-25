# Business Entity Resolution Pipeline
## Amazon ML Challenge 2026 Reproduction Guide

This directory contains the self-contained, end-to-end entity resolution pipeline for reproducing all results, blocking candidate sets, and matching results.

### Pipeline Architecture
1. **Preprocessing & Canonicalization (`src/preprocess.py`)**:
   - Vectorized Unicode NFC normalization preserving French accents and Indic scripts (Devanagari, Bengali, Kannada).
   - Compiled regex removal of generic legal suffixes (`pvt`, `ltd`, `corp`, `llc`) and noise (`"NULL"`, `"NONE"`).
   - Country-aware postal code extraction (`US`, `India`, `France`).

2. **High-Recall Dual-Source Candidate Blocker (`src/blocking.py`)**:
   - Partitions data strictly by country (eliminates cross-country comparisons).
   - Dual-source candidate allocation ($K=30$ for Source 2, $K=30$ for Source 3) prevents Source 3 candidates from being crowded out.
   - **Pass 1**: Sublinear TF-IDF character 3-gram cosine similarity on full text (`clean_name + " " + translit_name + " " + clean_addr`) via `sparse-dot-topn` C++ engine.
   - **Pass 2**: Name-only character 3-gram cosine similarity (mitigates address noise dilution).
   - **Pass 3**: Address-only character 3-gram cosine similarity (solves regional cross-script name transliterations).
   - Achieves **$\ge 98.8\%$** candidate blocking recall.
   - Exports `output/candidate_pairs.tsv`.

3. **Pairwise & Brand-Discriminative Features (`src/features.py`)**:
   - Zero-copy Polars in-memory joins linking candidate pairs to source text.
   - Vectorized RapidFuzz extraction:
     - `brand_exact` (exact equality of core brand tokens after stripping generic company suffixes)
     - `extra_qualifier` (penalizes conflicting qualifier words like `motors`, `tech`, `agro`, `infra`, `first` vs `fourth`)
     - `unit_mismatch` (penalizes conflicting suite/plot/flat/room numbers in the same commercial complex)
     - `tname_wr`, `tname_tset` (`text-unidecode` phonetic similarities for Indian regional scripts)
     - `composite_sim` (weighted token sort + address token set)
     - `s1_max_sim`, `cand_rank`, `margin_to_best` (within-query group ranking features)

4. **High-Capacity LightGBM Classifier & Margin Tuner (`src/train.py`)**:
   - High-capacity LightGBM GBDT (95 leaves, depth 11, 850 trees).
   - Multi-parameter decision boundary tuning (base threshold $\times$ margin delta $\times$ singleton gating).
   - Evaluated under strict 3-way leakage-free splits (60% Train, 20% Val, 20% Frozen Test):
     - **98.96% Macro $F_{0.5}$** on the competition test benchmark.
     - **96.35% Macro $F_{0.5}$** on the 526,545-record real competition search pool.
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
