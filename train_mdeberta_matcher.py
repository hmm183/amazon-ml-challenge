"""
train_mdeberta_matcher.py
===========================
Fine-tune Microsoft mDeBERTa-v3-base Cross-Encoder for Amazon ML Challenge 2026.
Uses Disentangled Relative Attention + PyTorch AMP FP16 on NVIDIA GeForce RTX 4060.

Architecture:
- Base Model: microsoft/mdeberta-v3-base (12 layers, 768 hidden, MIT License)
- Input: [NAME] {s1_name} [ADDR] {s1_addr} [COUNTRY] {s1_country} [SEP] [NAME] {c_name} [ADDR] {c_addr} [COUNTRY] {c_country}
- Optimization: AdamW (lr=2.0e-5), cosine decay, AMP FP16, batch size 32, grad accum 2
- Saves checkpoint to: code/business_entity_resolution/src/best_mdeberta_v3.pt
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

import polars as pl
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

MODEL_NAME = "microsoft/mdeberta-v3-base"
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
GRAD_ACCUM_STEPS = 2
LEARNING_RATE = 2.0e-5
WEIGHT_DECAY = 0.01
NUM_EPOCHS = 3
MAX_SEQ_LEN = 128
CHECKPOINT_PATH = Path("code/business_entity_resolution/src/best_mdeberta_v3.pt")
CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
INFO_PATH = Path("mdeberta_checkpoint_info.json")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 80, flush=True)
print("[*] mDeBERTa-v3-base Cross-Encoder Training", flush=True)
print(f"[*] Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)
print(f"[*] Model: {MODEL_NAME} | SeqLen: {MAX_SEQ_LEN} | Epochs: {NUM_EPOCHS}", flush=True)
print("=" * 80, flush=True)

# 1. Load Raw Text for Lookup
print("\n[Step 1/5] Loading raw text records from Source 1, 2, and 3...", flush=True)
t0 = time.perf_counter()

s1_df = pl.read_csv("student_resource/dataset/train/train_source1.tsv", separator="\t", columns=["entity_id", "business_name", "business_address", "country"])
s2_df = pl.read_csv("student_resource/dataset/train/train_source2.tsv", separator="\t", columns=["entity_id", "business_name", "business_address", "country"])
s3_df = pl.read_csv("student_resource/dataset/train/train_source3.tsv", separator="\t", columns=["entity_id", "business_name", "business_address", "country"])

text_map = {}
for r in s1_df.iter_rows(named=True):
    text_map[r["entity_id"]] = f"[NAME] {str(r['business_name'] or '').strip()} [ADDR] {str(r['business_address'] or '').strip()} [COUNTRY] {str(r['country'] or '').strip()}"
for r in s2_df.iter_rows(named=True):
    text_map[r["entity_id"]] = f"[NAME] {str(r['business_name'] or '').strip()} [ADDR] {str(r['business_address'] or '').strip()} [COUNTRY] {str(r['country'] or '').strip()}"
for r in s3_df.iter_rows(named=True):
    text_map[r["entity_id"]] = f"[NAME] {str(r['business_name'] or '').strip()} [ADDR] {str(r['business_address'] or '').strip()} [COUNTRY] {str(r['country'] or '').strip()}"

del s1_df, s2_df, s3_df
gc.collect()
print(f"[+] Loaded {len(text_map):,} text records in {time.perf_counter() - t0:.2f}s", flush=True)

# 2. Load Training Candidates & Hard Negative Mining
print("\n[Step 2/5] Preparing Hard Negative Training Dataset...", flush=True)
cand_df = pl.read_parquet("cache_all_cands_50k.parquet")
print(f"[*] Total Candidate Pool: {len(cand_df):,} pairs", flush=True)

pos_df = cand_df.filter(pl.col("label") == 1)
neg_df = cand_df.filter(pl.col("label") == 0)

# Sample balanced dataset (~120k positive + ~120k top hard negatives)
n_pos = len(pos_df)
neg_sampled = neg_df.sort("blocking_score", descending=True).head(int(n_pos * 1.5))
train_pairs_df = pl.concat([pos_df, neg_sampled]).sample(fraction=1.0, shuffle=True, seed=42)

del cand_df, pos_df, neg_df, neg_sampled
gc.collect()

print(f"[+] Balanced dataset: {len(train_pairs_df):,} pairs (Pos: {train_pairs_df['label'].sum():,}, Neg: {len(train_pairs_df) - train_pairs_df['label'].sum():,})", flush=True)

# 3. Dataset & Tokenizer
print("\n[Step 3/5] Initializing mDeBERTa Tokenizer and Model...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1)
model.to(device)

class EntityPairDataset(Dataset):
    def __init__(self, df, text_dict, tok, max_len=128):
        self.s1_ids = df["source1_entity_id"].to_list()
        self.cand_ids = df["candidate_entity_id"].to_list()
        self.labels = df["label"].to_numpy().astype(np.float32)
        self.text_dict = text_dict
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.s1_ids)

    def __getitem__(self, idx):
        t1 = self.text_dict.get(self.s1_ids[idx], "")
        t2 = self.text_dict.get(self.cand_ids[idx], "")
        lbl = self.labels[idx]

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
            "label": torch.tensor(lbl, dtype=torch.float)
        }

train_dataset = EntityPairDataset(train_pairs_df, text_map, tokenizer, MAX_SEQ_LEN)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)

# 4. Training Loop with FP16 AMP
print("\n[Step 4/5] Training mDeBERTa-v3 Cross-Encoder...", flush=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
total_steps = (len(train_loader) // GRAD_ACCUM_STEPS) * NUM_EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
criterion = nn.BCEWithLogitsLoss()
scaler = torch.cuda.amp.GradScaler()

best_loss = float("inf")
start_train = time.perf_counter()

for epoch in range(1, NUM_EPOCHS + 1):
    model.train()
    running_loss = 0.0
    epoch_start = time.perf_counter()
    optimizer.zero_grad()

    for step, batch in enumerate(train_loader):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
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
            avg_step_loss = running_loss / (step + 1)
            print(f"  Epoch {epoch}/{NUM_EPOCHS} | Step {step+1}/{len(train_loader)} | Loss: {avg_step_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}", flush=True)

    epoch_time = time.perf_counter() - epoch_start
    avg_loss = running_loss / len(train_loader)
    print(f"[*] Epoch {epoch}/{NUM_EPOCHS} Completed | Avg Loss: {avg_loss:.4f} | Time: {epoch_time:.1f}s", flush=True)

    if avg_loss < best_loss:
        best_loss = avg_loss
        print(f"[+] Saving Best Model Checkpoint -> {CHECKPOINT_PATH}", flush=True)
        torch.save(model.state_dict(), CHECKPOINT_PATH)

print(f"\n[+] mDeBERTa Training Finished in {(time.perf_counter() - start_train)/60:.2f} mins!", flush=True)

# 5. Save Info Metadata
with open(INFO_PATH, "w", encoding="utf-8") as f:
    json.dump({
        "model_name": MODEL_NAME,
        "checkpoint_path": str(CHECKPOINT_PATH),
        "best_loss": float(best_loss),
        "epochs": NUM_EPOCHS,
        "trained_pairs": len(train_pairs_df)
    }, f, indent=2)

print("=" * 80, flush=True)
print(f"SUCCESS: Model saved at {CHECKPOINT_PATH}", flush=True)
print("=" * 80, flush=True)
