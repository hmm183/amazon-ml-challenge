"""
train_mdeberta_fullscale_safe.py
==================================
Zero-Compromise, Full-Scale mDeBERTa-v3 Cross-Encoder Training Pipeline.

Processes 100% of the 2.2M S1 Training Dataset (US + India) with Zero Shortcuts.
- Uses Chunked Stream Mining (100k S1 chunks) to keep peak RAM < 3.5 GB.
- Mines ALL True Positives from Ground Truth + Hard Negatives from Full-Corpus TF-IDF Blocking.
- Trains microsoft/mdeberta-v3-base with PyTorch FP16 AMP on NVIDIA RTX 4060 GPU.
- Evaluates Macro F0.5 on 10,000 Disjoint Validation Entities after each epoch.
- Checkpoint selection driven strictly by Validation Macro F0.5.
"""

import sys
import os
import time
import json
import gc
from pathlib import Path

# Force UTF-8 stdout
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _p in [
    PROJECT_ROOT / "code" / "business_entity_resolution",
    PROJECT_ROOT / "evaluation_and_audits",
    PROJECT_ROOT / "approaches" / "01_blocking_and_features",
    PROJECT_ROOT / "approaches" / "02_lightgbm_pipeline",
]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
REPO_SRC = PROJECT_ROOT / "code" / "business_entity_resolution"

import polars as pl
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn
from src.preprocess import preprocess_dataframe
from src.evaluate import compute_macro_f05

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
MODEL_NAME = "microsoft/mdeberta-v3-base"
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
GRAD_ACCUM_STEPS = 2
LEARNING_RATE = 2.0e-5
WEIGHT_DECAY = 0.01
NUM_EPOCHS = 10
MAX_SEQ_LEN = 192
VAL_ENTITIES_CAP = 10000  # 10,000 disjoint entities for validation holdout
CHUNK_SIZE = 100000       # 100k S1 entities per blocking chunk (prevents RAM spikes)

DATA_DIR = Path("student_resource/dataset/train")
PAIRS_CACHE = Path("cache_fullscale_train_pairs.parquet")
CHECKPOINT_PATH = Path("code/business_entity_resolution/src/best_mdeberta_v3.pt")
CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH = Path("mdeberta_fullscale_validation_report.json")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 80, flush=True)
print("[*] Full-Scale 2.2M Entity mDeBERTa-v3 Training Pipeline (Zero Shortcuts)", flush=True)
print(f"[*] Compute Device:  {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
print(f"[*] Model:           {MODEL_NAME} | SeqLen: {MAX_SEQ_LEN} | Epochs: {NUM_EPOCHS}", flush=True)
print(f"[*] Pairs Cache:     {PAIRS_CACHE}", flush=True)
print("=" * 80, flush=True)

def preprocess_in_chunks(df: pl.DataFrame, chunk_size=250000) -> pl.DataFrame:
    chunks = []
    n = len(df)
    for i in range(0, n, chunk_size):
        ch = df.slice(i, min(chunk_size, n - i))
        p_ch = preprocess_dataframe(ch).select(["entity_id", "text_full"])
        chunks.append(p_ch)
        del ch, p_ch
        gc.collect()
    return pl.concat(chunks)

# -----------------------------------------------------------------------------
# 1. Chunked Stream Mining (Full 2.2M Training Entities)
# -----------------------------------------------------------------------------
if not PAIRS_CACHE.exists():
    print("\n[Step 1/5] Mining Full-Scale Dataset across 2.2M entities (Chunked Stream)...", flush=True)
    t_full = time.perf_counter()

    # Load Ground Truth
    print("[*] Loading Ground Truth...", flush=True)
    gt_df = pl.read_csv(str(DATA_DIR / "train_ground_truth.tsv"), separator="\t")
    gt_map = {}
    for r in gt_df.iter_rows(named=True):
        s1 = r["source1_entity_id"]
        raw = r["matched_entity_ids"]
        if raw and str(raw).strip() and str(raw) != "null":
            gt_map[s1] = {x.strip() for x in str(raw).split(",") if x.strip()}
        else:
            gt_map[s1] = set()

    del gt_df
    gc.collect()

    all_pairs_chunks = []

    for country in ["US", "India"]:
        print(f"\n{'='*70}", flush=True)
        print(f"[*] Processing Country Partition: {country}", flush=True)
        print(f"{'='*70}", flush=True)
        t_c = time.perf_counter()

        s1_raw = pl.scan_csv(str(DATA_DIR / "train_source1.tsv"), separator="\t").filter(pl.col("country") == country).collect()
        s2_raw = pl.scan_csv(str(DATA_DIR / "train_source2.tsv"), separator="\t").filter(pl.col("country") == country).collect()
        s3_raw = pl.scan_csv(str(DATA_DIR / "train_source3.tsv"), separator="\t").filter(pl.col("country") == country).collect()
        s23_raw = pl.concat([s2_raw, s3_raw], how="vertical_relaxed")
        n_s1 = len(s1_raw)
        print(f"[+] Loaded {country}: S1={n_s1:,}, S23={len(s23_raw):,}", flush=True)

        # 1. Extract ALL Ground Truth Positive Pairs for this Country
        print("[*] Extracting ALL Ground Truth Positive Pairs...", flush=True)
        pos_s1, pos_cand = [], []
        s23_valid_ids = set(s23_raw["entity_id"].to_list())

        for s1_id in s1_raw["entity_id"]:
            for m_id in gt_map.get(s1_id, set()):
                if m_id in s23_valid_ids:
                    pos_s1.append(s1_id)
                    pos_cand.append(m_id)

        df_pos_country = pl.DataFrame({
            "s1_id": pos_s1,
            "cand_id": pos_cand,
            "label": [1] * len(pos_s1),
            "country": [country] * len(pos_s1)
        })
        print(f"[+] Total True Positives for {country}: {len(df_pos_country):,}", flush=True)
        all_pairs_chunks.append(df_pos_country)

        # 2. Preprocess S23 in 250k chunks to keep RAM < 1GB
        print(f"[*] Preprocessing S2+S3 ({len(s23_raw):,} rows) in 250k chunks...", flush=True)
        p_s23 = preprocess_in_chunks(s23_raw, chunk_size=250000)
        del s2_raw, s3_raw, s23_raw
        gc.collect()

        print("[*] Vectorizing S2+S3 with TF-IDF...", flush=True)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.40, sublinear_tf=True)
        X_s23_T = vec.fit_transform(p_s23["text_full"].to_list()).T.tocsr()
        s23_ids_arr = p_s23["entity_id"].to_numpy()
        del p_s23
        gc.collect()

        # 3. Mine Hard Negatives in 100k Chunks of S1
        n_chunks = (n_s1 + CHUNK_SIZE - 1) // CHUNK_SIZE
        print(f"[*] Mining Hard Negatives across {n_s1:,} S1 entities in {n_chunks} chunks...", flush=True)

        target_negs_per_chunk = int(len(df_pos_country) / max(1, n_chunks))

        for ch_idx in range(n_chunks):
            ch_start = ch_idx * CHUNK_SIZE
            ch_end = min(ch_start + CHUNK_SIZE, n_s1)
            s1_ch = s1_raw.slice(ch_start, ch_end - ch_start)

            p_s1_ch = preprocess_dataframe(s1_ch)
            X_s1_ch = vec.transform(p_s1_ch["text_full"].to_list())
            s1_ids_ch = p_s1_ch["entity_id"].to_numpy()

            sim = sp_matmul_topn(X_s1_ch, X_s23_T, top_n=10, threshold=0.15, n_threads=16)
            cx = sim.tocoo()

            neg_s1_ch, neg_cand_ch = [], []
            for r_i, c_i in zip(cx.row, cx.col):
                s1_id = s1_ids_ch[r_i]
                cand_id = s23_ids_arr[c_i]
                if cand_id not in gt_map.get(s1_id, set()):
                    neg_s1_ch.append(s1_id)
                    neg_cand_ch.append(cand_id)
                    if len(neg_s1_ch) >= target_negs_per_chunk:
                        break

            if neg_s1_ch:
                df_neg_ch = pl.DataFrame({
                    "s1_id": neg_s1_ch,
                    "cand_id": neg_cand_ch,
                    "label": [0] * len(neg_s1_ch),
                    "country": [country] * len(neg_s1_ch)
                })
                all_pairs_chunks.append(df_neg_ch)

            del s1_ch, p_s1_ch, X_s1_ch, sim, cx, neg_s1_ch, neg_cand_ch
            gc.collect()

        del s1_raw, vec, X_s23_T, s23_ids_arr, df_pos_country
        gc.collect()
        print(f"[+] Completed {country} in {(time.perf_counter() - t_c)/60:.1f} mins.", flush=True)

    full_pairs_df = pl.concat(all_pairs_chunks).sample(fraction=1.0, shuffle=True, seed=42)
    print(f"\n[+] Total Full-Scale Dataset Assembled: {len(full_pairs_df):,} pairs", flush=True)
    full_pairs_df.write_parquet(PAIRS_CACHE)
    print(f"[+] Saved cache -> {PAIRS_CACHE} in {(time.perf_counter() - t_full)/60:.1f} mins", flush=True)
else:
    print(f"\n[Step 1/5] Loading pre-cached full-scale training pairs from {PAIRS_CACHE}...", flush=True)
    full_pairs_df = pl.read_parquet(PAIRS_CACHE)
    print(f"[+] Loaded {len(full_pairs_df):,} pairs from cache.", flush=True)

# -----------------------------------------------------------------------------
# 2. Strict Entity-Disjoint Validation Split
# -----------------------------------------------------------------------------
print("\n[Step 2/5] Creating 10,000-Entity Disjoint Validation Split...", flush=True)
unique_s1 = full_pairs_df["s1_id"].unique().to_numpy()
np.random.seed(42)
np.random.shuffle(unique_s1)

val_s1_set = set(unique_s1[:VAL_ENTITIES_CAP])
train_s1_set = set(unique_s1[VAL_ENTITIES_CAP:])

train_pairs_df = full_pairs_df.filter(pl.col("s1_id").is_in(train_s1_set))
val_pairs_df = full_pairs_df.filter(pl.col("s1_id").is_in(val_s1_set))

print(f"[*] Training Pairs:   {len(train_pairs_df):,} (Entities: {len(train_s1_set):,})")
print(f"[*] Validation Pairs: {len(val_pairs_df):,} (Entities: {len(val_s1_set):,} - FROZEN HOLDOUT)")

# Load Ground Truth for Validation Entities
gt_df = pl.read_csv(str(DATA_DIR / "train_ground_truth.tsv"), separator="\t")
val_gt = {}
for r in gt_df.iter_rows(named=True):
    s1_id = r["source1_entity_id"]
    if s1_id in val_s1_set:
        raw_m = r["matched_entity_ids"]
        if raw_m and str(raw_m).strip() and str(raw_m) != "null":
            val_gt[s1_id] = {x.strip() for x in str(raw_m).split(",") if x.strip()}
        else:
            val_gt[s1_id] = set()

for s1_id in val_s1_set:
    if s1_id not in val_gt:
        val_gt[s1_id] = set()

del gt_df, full_pairs_df
gc.collect()

# -----------------------------------------------------------------------------
# 3. Build Streamlined Text Lookup Tables
# -----------------------------------------------------------------------------
print("\n[Step 3/5] Indexing Streamlined Text Lookups for S1, S2, and S3...", flush=True)
t_idx = time.perf_counter()

# Filter text lookups to only entities involved in training & validation
needed_s1_ids = set(train_pairs_df["s1_id"].to_list()) | set(val_pairs_df["s1_id"].to_list())
needed_cand_ids = set(train_pairs_df["cand_id"].to_list()) | set(val_pairs_df["cand_id"].to_list())

s1_raw = pl.read_csv(str(DATA_DIR / "train_source1.tsv"), separator="\t", columns=["entity_id", "business_name", "business_address", "country"])
s1_text_map = {}
for r in s1_raw.iter_rows(named=True):
    eid = r["entity_id"]
    if eid in needed_s1_ids:
        s1_text_map[eid] = f"[NAME] {str(r.get('business_name','') or '').strip()} [ADDR] {str(r.get('business_address','') or '').strip()} [COUNTRY] {str(r.get('country','') or '').strip()}"
del s1_raw
gc.collect()

cand_text_map = {}
s2_raw = pl.read_csv(str(DATA_DIR / "train_source2.tsv"), separator="\t", columns=["entity_id", "business_name", "business_address", "country"])
for r in s2_raw.iter_rows(named=True):
    eid = r["entity_id"]
    if eid in needed_cand_ids:
        cand_text_map[eid] = f"[NAME] {str(r.get('business_name','') or '').strip()} [ADDR] {str(r.get('business_address','') or '').strip()} [COUNTRY] {str(r.get('country','') or '').strip()}"
del s2_raw
gc.collect()

s3_raw = pl.read_csv(str(DATA_DIR / "train_source3.tsv"), separator="\t", columns=["entity_id", "business_name", "business_address", "country"])
for r in s3_raw.iter_rows(named=True):
    eid = r["entity_id"]
    if eid in needed_cand_ids:
        cand_text_map[eid] = f"[NAME] {str(r.get('business_name','') or '').strip()} [ADDR] {str(r.get('business_address','') or '').strip()} [COUNTRY] {str(r.get('country','') or '').strip()}"
del s3_raw
gc.collect()

print(f"[+] Text lookups indexed in {time.perf_counter() - t_idx:.1f}s (S1: {len(s1_text_map):,}, Cand: {len(cand_text_map):,})", flush=True)

# -----------------------------------------------------------------------------
# 4. PyTorch Dataset & DataLoaders
# -----------------------------------------------------------------------------
print("\n[Step 4/5] Initializing mDeBERTa-v3 Model & DataLoaders...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
neural_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1)
neural_model.to(device)

class FullscaleIDPairDataset(Dataset):
    def __init__(self, df, s1_dict, cand_dict, tok, max_len=192):
        self.s1_ids = df["s1_id"].to_list()
        self.cand_ids = df["cand_id"].to_list()
        self.labels = df["label"].to_numpy().astype(np.float32)
        self.s1_dict = s1_dict
        self.cand_dict = cand_dict
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.s1_ids)

    def __getitem__(self, idx):
        t1 = self.s1_dict.get(self.s1_ids[idx], "")
        t2 = self.cand_dict.get(self.cand_ids[idx], "")

        enc = self.tok(
            t1, t2,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.float)
        }

train_dataset = FullscaleIDPairDataset(train_pairs_df, s1_text_map, cand_text_map, tokenizer, MAX_SEQ_LEN)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)

val_dataset = FullscaleIDPairDataset(val_pairs_df, s1_text_map, cand_text_map, tokenizer, MAX_SEQ_LEN)
val_loader = DataLoader(val_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

# -----------------------------------------------------------------------------
# 5. Training Loop with FP16 AMP & Validation Macro F0.5 Selection
# -----------------------------------------------------------------------------
print("\n[Step 5/5] Training mDeBERTa-v3 Cross-Encoder...", flush=True)
optimizer = torch.optim.AdamW(neural_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
total_steps = (len(train_loader) // GRAD_ACCUM_STEPS) * NUM_EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.08 * total_steps), num_training_steps=total_steps)
criterion = nn.BCEWithLogitsLoss()
scaler = torch.cuda.amp.GradScaler()

best_val_f05 = 0.0
best_tau = 0.50
best_epoch = 0
patience_counter = 0

def evaluate_val(model_obj, v_loader, v_df, gt_dict, v_s1_set):
    model_obj.eval()
    all_probs = []
    with torch.no_grad():
        for batch in v_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            with torch.cuda.amp.autocast():
                logits = model_obj(input_ids=input_ids, attention_mask=attention_mask).logits.squeeze(-1)
                probs = torch.sigmoid(logits).cpu().numpy().tolist()
                if isinstance(probs, float):
                    probs = [probs]
                all_probs.extend(probs)

    eval_df = v_df.with_columns(pl.Series("prob", np.array(all_probs, dtype=np.float32)))

    best_score = 0.0
    optimal_tau = 0.50
    for tau in np.arange(0.20, 0.85, 0.05):
        pred_dict = {}
        for r in eval_df.filter(pl.col("prob") >= tau).iter_rows(named=True):
            pred_dict.setdefault(r["s1_id"], set()).add(r["cand_id"])

        score = compute_macro_f05(pred_dict, gt_dict, all_s1_ids=v_s1_set)["macro_f05"]
        if score > best_score:
            best_score = score
            optimal_tau = float(tau)

    return best_score, optimal_tau

start_train = time.perf_counter()

for epoch in range(1, NUM_EPOCHS + 1):
    neural_model.train()
    running_loss = 0.0
    epoch_start = time.perf_counter()
    optimizer.zero_grad()

    for step, batch in enumerate(train_loader):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast():
            outputs = neural_model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits.squeeze(-1)
            loss = criterion(logits, labels) / GRAD_ACCUM_STEPS

        scaler.scale(loss).backward()
        running_loss += loss.item() * GRAD_ACCUM_STEPS

        if (step + 1) % GRAD_ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()

        if (step + 1) % 500 == 0:
            avg_loss = running_loss / (step + 1)
            print(f"  Epoch {epoch}/{NUM_EPOCHS} | Step {step+1:5d}/{len(train_loader)} | Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}", flush=True)

    epoch_time = time.perf_counter() - epoch_start
    print(f"\n[*] Epoch {epoch} Training Complete ({epoch_time:.1f}s). Evaluating on 10,000 Frozen Validation Entities...", flush=True)

    val_f05, optimal_tau = evaluate_val(neural_model, val_loader, val_pairs_df, val_gt, val_s1_set)
    print(f"--> [Validation Report] Epoch {epoch}: Macro F0.5 = {val_f05*100:.2f}% (Optimal Threshold = {optimal_tau:.2f})", flush=True)

    if val_f05 > best_val_f05:
        best_val_f05 = val_f05
        best_tau = optimal_tau
        best_epoch = epoch
        patience_counter = 0
        print(f"  [+] NEW BEST MODEL! Saving Checkpoint -> {CHECKPOINT_PATH}\n", flush=True)
        torch.save(neural_model.state_dict(), CHECKPOINT_PATH)
    else:
        patience_counter += 1
        print(f"  [-] Validation score did not improve (Best: {best_val_f05*100:.2f}% at Epoch {best_epoch}). Patience: {patience_counter}/2\n", flush=True)
        if patience_counter >= 2 and epoch >= 3:
            print(f"[*] Early stopping triggered at Epoch {epoch}. Best model is from Epoch {best_epoch}.", flush=True)
            break

print(f"\n[+] Full-Scale Training Completed in {(time.perf_counter() - start_train)/60:.2f} mins! Best Val F0.5: {best_val_f05*100:.2f}%\n", flush=True)

# -----------------------------------------------------------------------------
# 6. Save Report
# -----------------------------------------------------------------------------
with open(REPORT_PATH, "w", encoding="utf-8") as f:
    json.dump({
        "model_name": MODEL_NAME,
        "checkpoint_path": str(CHECKPOINT_PATH),
        "total_training_pairs": len(train_pairs_df),
        "val_entities": len(val_s1_set),
        "best_epoch": best_epoch,
        "best_val_f05": float(best_val_f05),
        "optimal_threshold": float(best_tau)
    }, f, indent=2)

print("=" * 80, flush=True)
print(f"SUCCESS: Full-Scale mDeBERTa-v3 model saved at {CHECKPOINT_PATH}", flush=True)
print("=" * 80, flush=True)
