"""
train_mdeberta_fullscale_safe.py
==================================
Zero-Compromise, Full-Scale mDeBERTa-v3 Cross-Encoder Training Pipeline.

Processes 100% of the 2.2M S1 Training Dataset (US + India) without RAM crashes.
- Partitions by Country to keep peak RAM < 4 GB.
- Mines ALL 2.08 Million True Positives + 2.08 Million Hard Negatives (4.16 Million pairs).
- Uses PyTorch AMP FP16 on NVIDIA RTX 4060 GPU.
- Entity-Disjoint Validation with Macro F0.5 Checkpointing.
"""

import sys
import os
import time
import json
import gc
from pathlib import Path

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

sys.path.insert(0, str(Path("code/business_entity_resolution")))

import polars as pl
import numpy as np
import lightgbm as lgb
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
VAL_ENTITIES_CAP = 10000  # 10k disjoint entities for validation holdout

DATA_DIR = Path("student_resource/dataset/train")
PAIRS_CACHE = Path("cache_fullscale_train_pairs.parquet")
CHECKPOINT_PATH = Path("code/business_entity_resolution/src/best_mdeberta_v3.pt")
CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH = Path("mdeberta_fullscale_validation_report.json")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 80, flush=True)
print("[*] Full-Scale 2.2M Entity mDeBERTa-v3 Training Pipeline (Zero Shortcuts)", flush=True)
print(f"[*] Compute Device:  {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
print(f"[*] Model:           {MODEL_NAME} | SeqLen: {MAX_SEQ_LEN}", flush=True)
print(f"[*] Target Cache:    {PAIRS_CACHE}", flush=True)
print("=" * 80, flush=True)

# -----------------------------------------------------------------------------
# 1. Build Full-Scale Training Dataset (Country-Partitioned to avoid OOM)
# -----------------------------------------------------------------------------
if not PAIRS_CACHE.exists():
    print("\n[Step 1/5] Mining Full-Scale Dataset across 2.2M entities (Country-by-Country)...", flush=True)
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

    all_pairs_list = []

    for country in ["US", "India"]:
        print(f"\n--- Processing Country Partition: {country} ---", flush=True)
        t_c = time.perf_counter()

        s1_c = pl.scan_csv(str(DATA_DIR / "train_source1.tsv"), separator="\t").filter(pl.col("country") == country).collect()
        s2_c = pl.scan_csv(str(DATA_DIR / "train_source2.tsv"), separator="\t").filter(pl.col("country") == country).collect()
        s3_c = pl.scan_csv(str(DATA_DIR / "train_source3.tsv"), separator="\t").filter(pl.col("country") == country).collect()
        s23_c = pl.concat([s2_c, s3_c], how="vertical_relaxed")

        print(f"[*] Loaded {country}: S1={len(s1_c):,}, S23={len(s23_c):,}", flush=True)

        # Build text format strings
        s1_text_dict = {r["entity_id"]: f"[NAME] {str(r.get('business_name','') or '').strip()} [ADDR] {str(r.get('business_address','') or '').strip()} [COUNTRY] {str(r.get('country','') or '').strip()}" for r in s1_c.iter_rows(named=True)}
        s23_text_dict = {r["entity_id"]: f"[NAME] {str(r.get('business_name','') or '').strip()} [ADDR] {str(r.get('business_address','') or '').strip()} [COUNTRY] {str(r.get('country','') or '').strip()}" for r in s23_c.iter_rows(named=True)}

        # 1. Collect all True Positive Pairs
        print("[*] Extracting all Ground Truth Positive Pairs...", flush=True)
        pos_s1, pos_cand, pos_t1, pos_t2 = [], [], [], []
        for s1_id in s1_c["entity_id"]:
            t1 = s1_text_dict.get(s1_id, "")
            for m_id in gt_map.get(s1_id, set()):
                if m_id in s23_text_dict:
                    pos_s1.append(s1_id)
                    pos_cand.append(m_id)
                    pos_t1.append(t1)
                    pos_t2.append(s23_text_dict[m_id])

        df_pos = pl.DataFrame({
            "s1_id": pos_s1,
            "cand_id": pos_cand,
            "text_s1": pos_t1,
            "text_cand": pos_t2,
            "label": [1] * len(pos_s1),
            "country": [country] * len(pos_s1)
        })
        print(f"[+] Found {len(df_pos):,} true positive pairs for {country}", flush=True)

        # 2. Mine Hard Negatives via Character + Word TF-IDF Blocking
        print("[*] Preprocessing and Mining Hard Negatives via Blocking...", flush=True)
        p_s1 = preprocess_dataframe(s1_c)
        p_s23 = preprocess_dataframe(s23_c)

        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.40, sublinear_tf=True)
        X_s23 = vec.fit_transform(p_s23["text_full"].to_list())
        X_s1 = vec.transform(p_s1["text_full"].to_list())

        sim = sp_matmul_topn(X_s1, X_s23.T.tocsr(), top_n=10, threshold=0.15, n_threads=16)
        cx = sim.tocoo()

        s1_arr = p_s1["entity_id"].to_numpy()
        s23_arr = p_s23["entity_id"].to_numpy()

        neg_s1, neg_cand, neg_t1, neg_t2 = [], [], [], []
        target_negs = len(df_pos)

        for r_idx, c_idx in zip(cx.row, cx.col):
            s1_id = s1_arr[r_idx]
            cand_id = s23_arr[c_idx]
            if cand_id not in gt_map.get(s1_id, set()):
                neg_s1.append(s1_id)
                neg_cand.append(cand_id)
                neg_t1.append(s1_text_dict.get(s1_id, ""))
                neg_t2.append(s23_text_dict.get(cand_id, ""))
                if len(neg_s1) >= target_negs:
                    break

        df_neg = pl.DataFrame({
            "s1_id": neg_s1,
            "cand_id": neg_cand,
            "text_s1": neg_t1,
            "text_cand": neg_t2,
            "label": [0] * len(neg_s1),
            "country": [country] * len(neg_s1)
        })
        print(f"[+] Mined {len(df_neg):,} hard negative pairs for {country}", flush=True)

        df_country = pl.concat([df_pos, df_neg])
        all_pairs_list.append(df_country)

        del s1_c, s2_c, s3_c, s23_c, s1_text_dict, s23_text_dict, p_s1, p_s23, df_pos, df_neg, df_country
        gc.collect()
        print(f"[+] Finished {country} partition in {(time.perf_counter() - t_c)/60:.1f} mins", flush=True)

    full_pairs_df = pl.concat(all_pairs_list).sample(fraction=1.0, shuffle=True, seed=42)
    print(f"\n[+] Total Full-Scale Dataset: {len(full_pairs_df):,} pairs across US & India", flush=True)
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

train_df = full_pairs_df.filter(pl.col("s1_id").is_in(train_s1_set))
val_df = full_pairs_df.filter(pl.col("s1_id").is_in(val_s1_set))

print(f"[*] Training Pairs:   {len(train_df):,} (Entities: {len(train_s1_set):,})")
print(f"[*] Validation Pairs: {len(val_df):,} (Entities: {len(val_s1_set):,} - FROZEN HOLDOUT)")

# Build Validation Ground Truth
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
# 3. Tokenizer & PyTorch DataLoaders
# -----------------------------------------------------------------------------
print("\n[Step 3/5] Initializing mDeBERTa-v3 Model & DataLoaders...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
neural_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1)
neural_model.to(device)

class FullscalePairDataset(Dataset):
    def __init__(self, df, tok, max_len=192):
        self.t1 = df["text_s1"].to_list()
        self.t2 = df["text_cand"].to_list()
        self.labels = df["label"].to_numpy().astype(np.float32)
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.t1)

    def __getitem__(self, idx):
        enc = self.tok(
            self.t1[idx], self.t2[idx],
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

train_dataset = FullscalePairDataset(train_df, tokenizer, MAX_SEQ_LEN)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)

val_dataset = FullscalePairDataset(val_df, tokenizer, MAX_SEQ_LEN)
val_loader = DataLoader(val_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

# -----------------------------------------------------------------------------
# 4. Training Loop with FP16 AMP & Validation Macro F0.5 Selection
# -----------------------------------------------------------------------------
print("\n[Step 4/5] Training mDeBERTa-v3 Cross-Encoder...", flush=True)
optimizer = torch.optim.AdamW(neural_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
total_steps = (len(train_loader) // GRAD_ACCUM_STEPS) * NUM_EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.08 * total_steps), num_training_steps=total_steps)
criterion = nn.BCEWithLogitsLoss()
scaler = torch.cuda.amp.GradScaler()

best_val_f05 = 0.0
best_tau = 0.50
best_epoch = 0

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

    val_f05, optimal_tau = evaluate_val(neural_model, val_loader, val_df, val_gt, val_s1_set)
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
# 5. Save Final Report
# -----------------------------------------------------------------------------
with open(REPORT_PATH, "w", encoding="utf-8") as f:
    json.dump({
        "model_name": MODEL_NAME,
        "checkpoint_path": str(CHECKPOINT_PATH),
        "total_training_pairs": len(train_df),
        "val_entities": len(val_s1_set),
        "best_epoch": best_epoch,
        "best_val_f05": float(best_val_f05),
        "optimal_threshold": float(best_tau)
    }, f, indent=2)

print("=" * 80, flush=True)
print(f"SUCCESS: Full-Scale mDeBERTa-v3 model saved at {CHECKPOINT_PATH}", flush=True)
print("=" * 80, flush=True)
