# Business Entity Resolution Pipeline
## Amazon ML Challenge 2026 Reproduction Guide

This directory contains the self-contained, end-to-end entity resolution pipeline for reproducing all results, blocking candidate sets, and matching results.

### Pipeline Architecture
1. **Preprocessing & Canonicalization (`src/preprocess.py`)**:
   - Vectorized Unicode NFC normalization preserving French accents and Indic scripts (Devanagari, Bengali, Kannada).
   - Compiled regex removal of generic legal suffixes (`pvt`, `ltd`, `corp`, `llc`) and noise (`"NULL"`, `"NONE"`).
   - Country-aware postal code extraction (`US`, `India`, `France`).

2. **High-Recall Country-Partitioned Candidate Blocker (`src/blocking.py`)**:
   - Partitions data strictly by country (eliminates cross-country comparisons).
   - **Pass 1**: Sublinear TF-IDF character 3-gram cosine similarity on full text (`clean_name + " " + clean_addr`) via `sparse-dot-topn` C++ engine.
   - **Pass 2**: Name-only character 3-gram cosine similarity (mitigates address noise dilution).
   - **Pass 3**: Address-only character 3-gram cosine similarity (solves regional cross-script name transliterations).
   - Unions passes and retains top-25 candidate records per Source 1 entity.
   - Exports `output/candidate_pairs.tsv`.

3. **Pairwise Feature Engineering (`src/features.py`)**:
   - Zero-copy Polars in-memory joins linking candidate pairs to source text.
   - Vectorized RapidFuzz extraction:
     - `composite_sim` (weighted token sort + address token set)
     - `blocking_score` (TF-IDF cosine)
     - `addr_token_set`, `addr_jaccard`, `addr_wratio`
     - `name_token_sort`, `name_wratio`, `name_token_set`
     - `prefix_ratio`, `digit_overlap`, `first_token_match`, `addr_first_match`

4. **LightGBM Classifier & Macro F_0.5 Threshold Tuner (`src/train.py`)**:
   - LightGBM binary classifier trained on ground-truth labeled candidate pairs.
   - Custom evaluation harness scanning probability thresholds to directly maximize macro-averaged F_0.5 and protect singletons.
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
    --test-dir ../../student_resource/dataset/test
```
