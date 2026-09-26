# Amazon ML Challenge 2026 — Video Notes

## Video overview

- **Title:** Amazon ML Challenge 2026
- **Topic:** Business Entity Resolution
- **Video duration:** ~5 minutes 56 seconds
- **Resolution:** 1920×1080
- **Core task:** Determine which business records from three independent data sources refer to the same real-world business when the sources do not share a common identifier.

---

## 1. Problem — Business Entity Resolution

The challenge is to resolve duplicate/related business records across **three independent sources**.

The same real-world business can appear in different forms:

- Different spellings of the business name
- Different formatting of the address
- Vendor-specific data formats
- Similar-looking but unrelated businesses

There is **no shared identifier** between the sources.

### Example shown

A business signs up as:

- **Business name:** Acme Robotics Inc
- **Business address:** 500 Market St, San Jose

The challenge explicitly says that phone and email may exist in reality, but **this challenge uses only name and address**.

---

## 2. Three-source setup

The video shows three representations of the same business:

| Source | Example name | Example address |
|---|---|---|
| Source 1 | Acme Robotics Inc. | 500 Market St, San Jose |
| Source 2 | Acme Robotics Incorporated | 500 Market Street, San Jose |
| Source 3 | Acme Robotics | Nr. City Hall, San Jose |

These are different records representing the same real-world entity.

The task is to determine which Source 2 and Source 3 records match each Source 1 entity.

---

## 3. Matching output

Entity resolution links every Source 1 entity to its matches.

A Source 1 entity can have:

- **Zero matches**
- **One match**
- **Many matches**

The video illustrates both true matches and look-alikes.

For example:

- `Acme Robotics Incorporated` → match
- `Acme Robotics Inc.` → match
- `Acme Bakery LLC` → look-alike / non-match

So the model must not simply rely on similar names.

---

# 4. Candidate generation / Blocking

The video introduces a `candidate_pairs.tsv` file.

### Why blocking is needed

Comparing every Source 1 record with every Source 2 and Source 3 record can create a very large number of comparisons.

Instead, records are first grouped into **blocking buckets** using a cheap key based on:

- Business name
- Business address

This creates smaller candidate sets.

### Example shown

A block such as:

> **Acme block**

contains records that look sufficiently related based on name/address.

The example shows a Source 1 record such as:

`S1-732914 - Acme Robotics Inc`

being associated with candidate records such as:

- `S2-118820`
- `S2-540221`
- `S3-905477`
- `S3-063118`

The important distinction is:

> Blocking creates a **shortlist of possible matches**. It does not decide which records are actually matches.

### Candidate-pair concept

The pipeline shown is approximately:

```text
Source 1 + Source 2 + Source 3
              ↓
           Blocking
              ↓
      candidate_pairs.tsv
              ↓
      Matching / filtering
              ↓
     matching_results.tsv
```

---

# 5. Matching model

After blocking, the model evaluates candidate records and keeps only the actual matches.

The video shows an example where a Source 1 entity has several candidates, but the final matching output contains only the true matches.

The final output is:

> `matching_results.tsv`

It contains **one row per Source 1 entity**.

A row can contain multiple matching Source 2 / Source 3 IDs.

---

# 6. Dataset

The challenge provides a **training set** and a **test set**.

## Training set

Contains:

- Records from all three sources
- Ground-truth labels
- Ground-truth file:

```text
train_ground_truth.tsv
```

The training data is intended to be used to build and evaluate the entity-resolution model.

## Test set

Contains:

- Records from the same three sources
- **No labels**

You must produce predictions for **every Source 1 entity**.

Those predictions are what the leaderboard evaluates.

### Ground-truth structure

The video states that ground truth is:

> One row per Source 1 entity.

The Source 1 ID maps to a **comma-separated list** of all matching Source 2 and Source 3 IDs.

Therefore, a single row contains the Source 1 entity's **full match set**.

If the Source 1 entity has no matches, the match list is empty.

### File format

All files are:

```text
.tsv
```

They are tab-separated, so read them using:

```python
pd.read_csv("file.tsv", sep="\t")
```

---

# 7. What you submit

The video distinguishes between the file used during the challenge and the final package.

## During the challenge

Upload:

```text
matching_results.tsv
```

This is:

> **The only file scored on the leaderboard.**

It should contain:

- One row per Source 1 entity
- The predicted Source 2 / Source 3 matches
- An empty list when there is no match

## Final submission package

The final package is a `.zip` containing:

```text
output/
├── matching_results.tsv
└── candidate_pairs.tsv

code/
└── ... runnable pipeline ...

Documentation_template.md
```

### Final package components

#### `output/matching_results.tsv`

The final predicted matches.

#### `output/candidate_pairs.tsv`

The blocking/candidate-generation output.

#### `code/`

The runnable code/pipeline used to generate the results.

#### `Documentation_template.md`

Documentation describing the methodology.

---

# 8. Validation

The video explicitly recommends running:

```text
utils/validate_submission.py
```

before submitting.

Purpose:

> Catch formatting errors before submission.

So the workflow should include validation before creating the final ZIP.

---

# 9. Evaluation / Judging

The leaderboard uses a **macro F0.5, precision-weighted** metric.

The formula shown in the video is:

```text
F0.5 = (1.25 × Precision × Recall)
       --------------------------------
       (0.25 × Precision + Recall)
```

Equivalently:

```text
Fβ = (1 + β²)PR / (β²P + R)

where β = 0.5
```

This weighting gives **more importance to precision than recall**.

---

# 10. Important judging tips from the video

## False merges are costly

The video states:

> A false merge costs about twice as much as a miss, so when unsure, do not merge.

In practical terms:

- Incorrectly declaring two different businesses to be the same is heavily penalized.
- Precision matters substantially.
- Avoid aggressive matching when the evidence is weak.

This is particularly important because the challenge allows a Source 1 entity to have zero, one, or many matches.

---

## Singletons

The video defines **singletons** as Source 1 entities with:

> No match in Source 2 or Source 3.

For a singleton:

```text
empty list → full 1.0 score
any predicted match → 0 score
```

Therefore, detecting true unmatched Source 1 entities is important.

---

## Blocking affects recall

The video emphasizes:

> Blocking sets your recall ceiling.

Reason:

```text
If a true match is never placed in the candidate set,
the matching model cannot recover it later.
```

Therefore, candidate generation is a critical part of the solution.

The video specifically recommends investing in blocking first.

---

## Regional patterns

The video says to:

> Account for region-specific patterns in both names and addresses.

This means normalization/matching logic should not assume that every location formats:

- Business names
- Addresses
- Abbreviations
- Local conventions

in exactly the same way.

---

# 11. External data restriction

A major rule shown in the video:

> **No external data lookup.**

The following are explicitly prohibited:

- External databases
- External APIs
- Geocoding services

The solution must use:

> **Only the provided data.**

This means the model should not call an external business directory, Google Maps/geocoding API, OpenStreetMap lookup, etc. to resolve entities.

---

# 12. Practical solution architecture implied by the video

A sensible pipeline based directly on the challenge structure is:

```text
                 ┌───────────────────┐
                 │ Source 1 records  │
                 └─────────┬─────────┘
                           │
                           │
                 ┌─────────▼─────────┐
                 │ Source 2 + Source │
                 │ 3 records         │
                 └─────────┬─────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Name/address        │
                │ normalization       │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Blocking / candidate│
                │ generation          │
                └──────────┬──────────┘
                           │
                           ▼
                  candidate_pairs.tsv
                           │
                           ▼
                ┌─────────────────────┐
                │ Candidate matching  │
                │ / scoring            │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Precision-oriented  │
                │ decision threshold   │
                └──────────┬──────────┘
                           │
                           ▼
                 matching_results.tsv
                           │
                           ▼
                validate_submission.py
                           │
                           ▼
                       final ZIP
```

---

# 13. Key takeaways

### The actual ML problem

This is fundamentally an **entity-resolution / record-linkage** problem:

```text
Different records
       ↓
Same real-world business?
       ↓
Match / no match
```

### The important fields

The video specifically centers the challenge on:

```text
Business name
Business address
```

Phone and email are mentioned as real-world fields but are **not used by this challenge**.

### The prediction unit

The prediction is made **for every Source 1 entity**.

### The output can be one-to-many

A Source 1 entity may map to:

```text
zero matches
one match
multiple matches
```

### Candidate generation is separate from final matching

```text
Blocking ≠ matching
```

Blocking creates candidates; the matching stage decides which candidates are true matches.

### Precision matters

Because the evaluation is F0.5 / precision-weighted and false merges are more costly than misses, the system should be conservative about uncertain matches.

### No external information

Everything must be resolved using the supplied challenge data.

---

# 14. Recommended implementation checklist

Based on the video, the implementation should cover:

- [ ] Load all three source datasets.
- [ ] Load `train_ground_truth.tsv`.
- [ ] Inspect regional/name/address patterns.
- [ ] Normalize names.
- [ ] Normalize addresses.
- [ ] Build efficient blocking keys.
- [ ] Generate `candidate_pairs.tsv`.
- [ ] Ensure blocking has high recall.
- [ ] Build candidate-level matching features.
- [ ] Score candidate pairs.
- [ ] Tune decisions with the precision-weighted objective.
- [ ] Explicitly handle singleton/no-match entities.
- [ ] Generate `matching_results.tsv` for every Source 1 entity.
- [ ] Ensure multiple matches can be represented.
- [ ] Run `utils/validate_submission.py`.
- [ ] Package the runnable code.
- [ ] Include `Documentation_template.md`.
- [ ] Create the final ZIP.

---

## One-line summary

> **Use the supplied name/address data to generate high-recall candidate matches across three business sources, then apply a precision-oriented entity-resolution model to produce the complete match set for every Source 1 entity, without using external data.**
