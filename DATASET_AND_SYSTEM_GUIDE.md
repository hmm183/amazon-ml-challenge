# Amazon ML Challenge 2026: Business Entity Resolution
## Master Dataset & Engineering Guide for Teammates & AI Assistants

> **Quick Summary**: This document provides an exhaustive technical breakdown of the Amazon ML Challenge 2026 dataset, noise patterns, evaluation metric, 2-stage pipeline architecture, and instructions for sharing data with LLMs (ChatGPT / Claude / Gemini) without memory crashes.

---

## 1. Challenge Overview & Core Objective

In large-scale commercial platforms, business identity data arrives from multiple independent sources with inconsistent, noisy, and abbreviated fields. No common primary keys or global IDs exist across sources.

* **Task**: Perform **Business Entity Resolution (ER)** across 3 independent data sources (`Source 1`, `Source 2`, `Source 3`).
* **Reference Source**: **Source 1** is the deduplicated master reference source.
* **Goal**: For every entity in **Source 1**, identify all matching entities from **Source 2** and **Source 3**.
* **Cardinality**:
  * One-to-many: An entity in S1 can match multiple entities in S2 and S3.
  * One-to-one: An entity in S1 can match exactly one entity in S2 or S3.
  * One-to-zero (**Singletons**): ~5.6% of S1 entities have **zero** matches in S2 or S3.
* **Countries**:
  * **Training Set**: `US` (~60%) and `India` (~40%).
  * **Test Set**: `India` (~46.6%), `US` (~38.4%), and `France` (~15.0%).
  * ⚠️ *Critical Rule*: `France` appears **only in the test set** (zero-shot country transfer). Pipelines must treat `country` as an open set and never filter out or one-hot restrict countries to `{US, India}`.

---

## 2. Dataset Inventory & Schema Breakdown

The complete dataset comprises **7 TSV files** totaling **~2.40 GB** and **26,436,000+ total rows**.

### A. Dataset File Catalog

| File Name | Split | Rows | File Size | Description |
| :--- | :--- | :--- | :--- | :--- |
| `train_source1.tsv` | Train | **2,206,821** | 200.34 MB | Reference entities (deduplicated master). |
| `train_source2.tsv` | Train | **5,034,616** | 466.63 MB | Query source 2 candidate records. |
| `train_source3.tsv` | Train | **5,285,603** | 480.37 MB | Query source 3 candidate records. |
| `train_ground_truth.tsv` | Train | **2,206,821** | 121.13 MB | True matches for every `train_source1` entity. |
| `test_source1.tsv` | Test | **1,732,544** | 166.91 MB | Reference entities for leaderboard evaluation. |
| `test_source2.tsv` | Test | **4,887,273** | 485.86 MB | Test query source 2 records. |
| `test_source3.tsv` | Test | **5,082,316** | 482.56 MB | Test query source 3 records. |
| **Total** | | **26,435,994** | **~2,403.8 MB** | |

### B. Table Schemas

#### 1. Entity Sources (`train_source*.tsv` and `test_source*.tsv`)
All source files share the exact same 4 columns, separated by tabs (`\t`):

```
entity_id [TAB] business_name [TAB] business_address [TAB] country
```

* `entity_id` *(string)*: Unique identifier prefixed by source:
  * `S1-xxxxxxxxx` (Source 1)
  * `S2-xxxxxxxxx` (Source 2)
  * `S3-xxxxxxxxx` (Source 3)
* `business_name` *(string)*: Registered or DBA business name with noise, typos, legal suffix variations.
* `business_address` *(string)*: Street, colony, landmark, city, state, postal code (often comma-separated or scrambled).
* `country` *(string)*: Country label (`US`, `India`, or `France`).

#### 2. Ground Truth (`train_ground_truth.tsv`)
Two columns separated by a tab (`\t`):

```
source1_entity_id [TAB] matched_entity_ids
```

* `source1_entity_id` *(string)*: Corresponds exactly to an `entity_id` from `train_source1.tsv`.
* `matched_entity_ids` *(string)*: Comma-separated list of matching S2/S3 entity IDs (e.g. `S2-157377754,S2-517291332,S3-997698194`).
  * Empty for singletons (`""` or `NaN`).

---

## 3. Ground Truth Statistics & Distribution

From analysis of the 2.2 million training rows:

* **Singleton Rate**: **5.59%** (~123,000 entities in train have zero matches).
* **Match Count Distribution**:
  * 1 match: ~5.4%
  * 2 matches: ~16.8%
  * 3 matches: ~24.2%
  * 4 matches: ~22.1%
  * 5 matches: ~14.6%
  * 6+ matches: ~11.3%
* **Key Insight**: When an entity does match, it typically matches across **both** Source 2 and Source 3 simultaneously.

---

## 4. Empirical Noise Patterns & Real Dataset Examples

Inspection of actual ground truth pairs reveals distinct categories of data noise:

### 1. Typo & Character Encoding Corruption
* `S1`: `Orelee's Barbershop`
* `S2-517291332`: `Orelee's Brbershop` *(corrupted character / encoding glitch)*
* *Mitigation*: Phonetic encoders (Metaphone), byte-level tokenizers, Levenshtein distance, non-ASCII normalization.

### 2. Name Word Duplication & Modifier Insertion
* `S1`: `Prabhav Business Center`
* `S2-587230276`: `Prabhav Center Center` *(word duplication)*
* `S3-440254853`: `Mr Prabhav Business Services` *(prefix & suffix alteration)*
* *Mitigation*: Jaccard token overlap, TF-IDF cosine similarity, n-gram matching.

### 3. Address Permutation & Landmark Injection (India)
* `S1`: Standard postal address.
* `S2`: `HN 567 797, LAKE TOWN BLOCK A, KOLKATA, NULL, West Bengal` *(contains literal `"NULL"` text, municipal house numbering)*.
* *Mitigation*: Regex stripping of `"NULL"`, `"NONE"`, landmark extraction ("Near ...", "Opp ...").

### 4. Address Component Transposition (US)
* `S1`: `1795 Westchester Drive, High Point, NC`
* `S2`: `1795 WESTCHESTER DRIVE, NC, HIGH POINT` *(State placed before City, all uppercase)*
* *Mitigation*: Unordered token set matching, postal code / zip-code isolation.

### 5. Legal Suffixes & Abbreviations
* `Corp` ↔ `Corporation`, `Pvt Ltd` ↔ `Private Limited`, `Inc` ↔ `Incorporated`, `Co` ↔ `Company`.
* *Mitigation*: Pre-processing canonicalization dictionary.

---

## 5. Evaluation Metric: Macro-Averaged $F_{0.5}$

Submissions are evaluated on **Macro-Averaged $F_{0.5}$ score** across every Source 1 entity in the test set.

### Mathematical Formula:
$$F_{0.5} = \frac{(1 + 0.5^2) \times \text{Precision} \times \text{Recall}}{0.5^2 \times \text{Precision} + \text{Recall}} = \frac{1.25 \times \text{Precision} \times \text{Recall}}{0.25 \times \text{Precision} + \text{Recall}}$$

### Critical Strategic Implications:
1. **Precision is Weighted 2x Over Recall**:
   * False Positives (linking two different companies) are penalized twice as heavily as False Negatives (missing a real match).
   * **Rule of Thumb**: When in doubt, do **not** predict a match unless model confidence is high.
2. **Singleton Scoring Dynamics**:
   * For a singleton entity (true matches = 0):
     * If you predict empty `""` $\rightarrow$ **Score = 1.0**.
     * If you predict even a single false match $\rightarrow$ **Score = 0.0**.
   * Since ~5.6% of test entities are singletons, a high precision threshold directly protects this ~5.6% chunk of the leaderboard score.

---

## 6. Two-Stage System Architecture

Because comparing 1.73M test S1 records against 9.9M (S2 + S3) records requires $\approx 1.7 \times 10^{13}$ pairwise comparisons, brute force is mathematically impossible. A strict two-stage pipeline is required:

```
[Source 1 Entity] ───► [Stage 1: Blocking / Candidate Retrieval]
                             │
                             ▼  (Top 10-30 Candidates per S1)
                       [candidate_pairs.tsv]
                             │
                             ▼
                       [Stage 2: Precision Matching Model (Cross-Encoder / GBDT)]
                             │
                             ▼  (Threshold Filter tuned for F_0.5)
                       [matching_results.tsv]
```

### Stage 1: Candidate Generation (Blocking)
* **Output**: `candidate_pairs.tsv`
* **Objective**: Ultra-high recall ($\ge 95\%$) while cutting comparison space by $99.99\%$.
* **Techniques**:
  1. **Hard Country Filter**: Records must match on `country` (India matches India, US matches US, France matches France).
  2. **Inverted Index / BM25**: Index business name tokens and postal codes.
  3. **MinHash LSH / TF-IDF**: Quick character n-gram cosine matching.
  4. **Dense Bi-Encoder (Sentence-Transformers)**: Approximate nearest neighbors via FAISS / HNSW.

### Stage 2: Matching Model & Classification
* **Output**: `matching_results.tsv`
* **Objective**: Maximum precision ($F_{0.5}$ optimal thresholding).
* **Techniques**:
  1. **Feature Engineering + LightGBM / CatBoost**:
     * Token overlap: Jaccard, Dice, overlap coefficient.
     * Edit distances: Levenshtein ratio, Jaro-Winkler, Damerau-Levenshtein.
     * Address token intersection, numbers/digits exact match ratio.
  2. **Cross-Encoder Transformer**:
     * Small, fast cross-encoder (e.g. `DeBERTa-v3-small` or `MiniLM-L6-v2`) scoring `[CLS] S1_name [SEP] S2_name [SEP] S1_addr [SEP] S2_addr`.
     * *Constraint*: Model must have MIT/Apache 2.0 license and $\le 8\text{B}$ parameters.

---

## 7. Submission Rules & Format Verification

The final submission package requires two files in an `output/` directory:

### 1. `matching_results.tsv` (Leaderboard Scored File)
```tsv
source1_entity_id	matched_entity_ids
S1-00001	S2-00047,S2-00193,S3-00812
S1-00002	S3-00004
S1-00003	
```
* Exactly one row per test S1 entity (all 1,732,544 rows must be present).
* No duplicates within an ID list.
* Empty string for singletons.
* Tab-separated (`\t`), no quotation marks.

### 2. `candidate_pairs.tsv` (Pipeline Verification File)
```tsv
source1_entity_id	candidate_entity_ids
S1-00001	S2-00047,S2-00193,S3-00812,S3-00999
S1-00002	S3-00004
S1-00003	
```
* Every matched ID in `matching_results.tsv` **must be a subset** of `candidate_pairs.tsv`.

### Local Validation:
Always run the official validator before uploading:
```bash
python student_resource/utils/validate_submission.py \
    --matching output/matching_results.tsv \
    --candidate output/candidate_pairs.tsv \
    --test-dir student_resource/dataset/test
```

---

## 8. High-Performance Local Setup for Teammates

### Why Standard Pandas Will Crash Your RAM
Loading a 5.2M row TSV in vanilla `pandas` consumes **4 GB to 8 GB of RAM** per file. Loading S1, S2, and S3 simultaneously will cause an Out-Of-Memory (OOM) crash on most laptops (16 GB RAM).

### Recommended Fast Loading Tools:
1. **Polars** (10x faster, zero-copy memory footprint):
   ```python
   import polars as pl
   df = pl.read_csv("student_resource/dataset/train/train_source1.tsv", separator="\t")
   ```
2. **DuckDB** (Direct SQL queries on TSVs without loading into memory):
   ```python
   import duckdb
   duckdb.sql("SELECT * FROM 'student_resource/dataset/train/train_source1.tsv' WHERE country = 'US' LIMIT 10").show()
   ```
3. **Pandas with Chunking**:
   ```python
   import pandas as pd
   for chunk in pd.read_csv("student_resource/dataset/train/train_source2.tsv", sep="\t", chunksize=100_000):
       process(chunk)
   ```

---

## 9. How to Share the Dataset with ChatGPT / Claude / LLMs

### The Problem:
* The full dataset is **2.4 GB (~600 Million tokens)**.
* ChatGPT's file upload limit is 512 MB, and its Advanced Data Analysis / Code Interpreter sandbox environment has only **1 GB to 2 GB of RAM** and a 60-second execution timeout.
* Uploading a raw 500 MB TSV into ChatGPT will immediately cause an **OOM crash** or **execution timeout**.

### The 4 Proven Solutions:

---

### Solution 1: Use the Generated Mini-Sample (Recommended)
We have built an automated sampler (`create_chatgpt_sample.py`) that generated a **1.45 MB complete mini-dataset** in `student_resource/chatgpt_sample/`.

#### Contents of `chatgpt_sample/`:
* `train/train_source1.tsv` (500 records - 60% US, 40% India)
* `train/train_ground_truth.tsv` (500 rows, 1,786 matching IDs + true singletons)
* `train/train_source2.tsv` (5,958 records containing true matches + negative distractors)
* `train/train_source3.tsv` (6,228 records containing true matches + negative distractors)
* `test/test_source1.tsv` (200 records - US, India, and France)
* `test/test_source2.tsv` & `test_source3.tsv` (1,000 records each)

#### How to Share with ChatGPT:
1. Zip the `chatgpt_sample` folder:
   ```bash
   tar -czf chatgpt_sample.tar.gz -C student_resource chatgpt_sample
   # Or on Windows PowerShell:
   Compress-Archive -Path student_resource\chatgpt_sample\* -DestinationPath chatgpt_sample.zip
   ```
2. Upload `chatgpt_sample.zip` (or individual small TSVs) directly into ChatGPT.
3. ChatGPT's Code Interpreter can load, explore, train baseline models, and debug code in seconds without crashing.

---

### Solution 2: Share the Pre-Computed Data Profile JSON
You can paste the contents of `student_resource/dataset_profile.json` into any ChatGPT chat window:

```json
{
  "challenge": "Amazon ML Challenge 2026 - Business Entity Resolution",
  "metric": "F_0.5 macro-averaged per Source 1 entity",
  "files": {
    "train_source1": {"rows": 2206821, "columns": ["entity_id", "business_name", "business_address", "country"], "countries": {"US": "60%", "India": "40%"}},
    "train_source2": {"rows": 5034616, "columns": ["entity_id", "business_name", "business_address", "country"]},
    "train_source3": {"rows": 5285603, "columns": ["entity_id", "business_name", "business_address", "country"]},
    "train_ground_truth": {"rows": 2206821, "singletons_pct": 5.59, "median_matches_per_entity": 3},
    "test_source1": {"rows": 1732544, "countries": {"India": "46.6%", "US": "38.4%", "France": "15.0%"}}
  }
}
```

---

### Solution 3: Copy-Paste Master Prompt for ChatGPT

When starting a new conversation with ChatGPT or Claude, copy and paste the prompt below:

````markdown
You are an expert Machine Learning Engineer specializing in Large-Scale Entity Resolution (Record Linkage).

I am participating in the Amazon ML Challenge 2026: Business Entity Resolution.
Here is the exact dataset specification and problem formulation:

1. OBJECTIVE:
- For every Source 1 entity, predict all matching entity IDs from Source 2 and Source 3.
- Cardinality: 1-to-many, 1-to-1, and 1-to-0 (singletons: 5.6% of entities have zero matches).

2. DATASET SCALE:
- Train: Source 1 (2.2M rows), Source 2 (5.03M rows), Source 3 (5.29M rows), Ground Truth (2.2M rows).
- Test: Source 1 (1.73M rows), Source 2 (4.89M rows), Source 3 (5.08M rows).
- Columns in all source tables: [entity_id, business_name, business_address, country]
- Ground truth columns: [source1_entity_id, matched_entity_ids] (comma-separated IDs)
- Countries: Train has {US: 60%, India: 40%}. Test has {India: 46.6%, US: 38.4%, France: 15.0%}.
- Notice: France is UNSEEN in training data (zero-shot transfer required).

3. EVALUATION METRIC:
- Macro-averaged F_0.5 score per Source 1 entity:
  F_0.5 = (1.25 * Precision * Recall) / (0.25 * Precision + Recall)
- Precision is weighted 2x heavier than Recall. False positives are heavily penalized.
- Correctly predicting empty for a singleton gives 1.0; a single false match drops it to 0.0.

4. SYSTEM CONSTRAINTS:
- Brute-force pairwise comparison is impossible (~17 trillion pairs).
- We require a 2-stage pipeline:
  Stage 1: Blocking / Candidate Generation (producing candidate_pairs.tsv, target recall >= 95%, max 20-30 candidates/entity)
  Stage 2: Precision Matching & Threshold Tuning (producing matching_results.tsv)
- External lookup (Google Maps, geocoding APIs, web search) is STRICTLY PROHIBITED.

I will share sample records or code tasks with you. Please help me design high-recall blocking keys, fast string similarity features, and a high-precision scoring pipeline.
````

---

### Solution 4: Concrete Edge-Case Prompts for Few-Shot Learning

To get ChatGPT to design specific feature extractors or rules, paste concrete noisy pairs like this:

````markdown
Here are real noisy pairs from the dataset that match the same business entity:

Case 1 (US - Suffix + Address permutation):
S1: Orelee's Barbershop | 1795 Westchester Drive, NC, HIGH POINT | US
S2 Match: Orelee's Brbershop | 1795 Westchester Drive, HIGH POINT, NC | US

Case 2 (India - Word duplication + Landmark):
S1: Prabhav Business Center | Kolkatta, West Bengal | India
S2 Match: Prabhav Center Center | HN 567 797, LAKE TOWN BLOCK A, KOLKATA, NULL, West Bengal | India
S3 Match: Mr Prabhav Business Services | Block A Lake Town, Kolkata | India

What feature engineering and pre-processing functions will capture these matches without yielding false positives?
````

---

## 10. Repository Best Practices

1. **Git Protocol**:
   * **Never commit the `dataset/` directory**. The `.gitignore` has been pre-configured to exclude all `.tsv`, `.csv`, `.pt`, and `__MACOSX` files.
2. **Reproducibility**:
   * Place pipeline scripts under `code/business_entity_resolution/src/`.
   * Pin all dependencies in `code/business_entity_resolution/requirements.txt`.
3. **Leaderboard Submissions**:
   * Generate `output/matching_results.tsv` and `output/candidate_pairs.tsv`.
   * Test with `validate_submission.py`.
   * Upload `matching_results.tsv` to the challenge portal.
