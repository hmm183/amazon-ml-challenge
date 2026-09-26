# Approach 5: Full-Scale `mDeBERTa-v3-base` Cross-Encoder

This track explores Microsoft's disentangled-attention multilingual **`microsoft/mdeberta-v3-base`** cross-encoder with entity-disjoint validation, stratified hard negatives, and streaming chunked preprocessing to scale across all 2.2M Source 1 entities on consumer hardware.

## Core Logic

1. **Strict Entity-Disjoint Validation (`train_mdeberta_matcher.py`)**:
   - Ensures zero Source 1 entity overlap between training and validation.
   - Uses extended context length (`MAX_SEQ_LEN = 192`) to prevent long commercial addresses from being truncated.
   - Mines multi-bucket stratified hard negatives: name collisions (same business name, different branch), address collisions (same building/complex, different business), and high-TF-IDF false positives.
2. **Memory-Safe Streaming Full-Scale Training (`train_mdeberta_fullscale_safe.py`)**:
   - Partitions data by country (`country` loop) and preprocesses in `250k`-row chunks (mining in `100k` S1 batches) to keep peak host RAM under **3.5 GB** while processing 100% of the 2.2M S1 dataset.
   - Evaluates Macro $F_{0.5}$ on 10,000 disjoint validation entities per epoch on RTX 4060 GPU with FP16 AMP.

## Files

| File | Purpose |
| :--- | :--- |
| `train_mdeberta_matcher.py` | Leakage-free stratified hard-negative trainer and LightGBM blend ablation |
| `train_mdeberta_fullscale_safe.py` | Country-partitioned chunked streaming full-scale trainer (<3.5 GB peak RAM) |
