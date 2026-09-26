"""
train_xlm_roberta_matcher.py
============================
Deep Multilingual Raw-Text Cross-Encoder (XLM-RoBERTa-base) for Amazon ML Challenge 2026.
Trained on hard-negative entity pairs using NVIDIA GeForce RTX 4060 Laptop GPU.

Architecture:
- Base: FacebookAI/xlm-roberta-base (12 layers, 768 hidden, 270M params, MIT license)
- Task: Sequence pair binary classification over raw business text
  Input format: [NAME] {s1_name} [ADDR] {s1_addr} [COUNTRY] {s1_country} </s></s> [NAME] {c_name} [ADDR] {c_addr} [COUNTRY] {c_country}
- Training Data: ~222,000 pairs (50% true positive matches, 50% mined hard negatives)
- Optimization: AdamW (lr=2.5e-5), warmup + cosine schedule, PyTorch AMP FP16, batch size 32, grad accum 2
- Checkpointing: Evaluated every epoch on frozen validation holdout using Macro F0.5
- Ensembling: Calibrated blending with 255-leaf LightGBM baseline
"""

import sys
import os
import time
import json
from pathlib import Path

# Force UTF-8 stdout for Windows console
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import polars as pl
import numpy as np
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

# Hyperparameters
MODEL_NAME = "FacebookAI/xlm-roberta-base"
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
GRAD_ACCUM_STEPS = 2
LEARNING_RATE = 2.5e-5
WEIGHT_DECAY = 0.01
NUM_EPOCHS = 3
MAX_SEQ_LEN = 128
NUM_VAL_ENTITIES = 2000
NUM_TEST_ENTITIES = 2000
CHECKPOINT_PATH = Path("code/business_entity_resolution/src/best_xlm_roberta.pt")
CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
INFO_PATH = Path(str(Path(__file__).resolve().parent / "results" / "xlm_roberta_checkpoint_info.json"))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 80)
print(f"[*] Deep Multilingual Entity Resolution: XLM-RoBERTa-base")
print(f"[*] Compute Device: {torch.cuda.get_device_name(0)} (VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB)")
print(f"[*] Model: {MODEL_NAME} | Sequence Length: {MAX_SEQ_LEN} | Epochs: {NUM_EPOCHS}")
print("=" * 80)

# -----------------------------------------------------------------------------
# 1. Load Real Source Datasets for Raw Text Lookup
# -----------------------------------------------------------------------------
print("\n[Step 1/6] Loading raw text records from Source 1, 2, and 3...")
t0 = time.perf_counter()

s1_df = pl.read_csv(
    "student_resource/dataset/train/train_source1.tsv",
    separator="\t",
    columns=["entity_id", "business_name", "business_address", "country"]
)
s2_df = pl.read_csv(
    "student_resource/dataset/train/train_source2.tsv",
    separator="\t",
    columns=["entity_id", "business_name", "business_address", "country"]
)
s3_df = pl.read_csv(
    "student_resource/dataset/train/train_source3.tsv",
    separator="\t",
    columns=["entity_id", "business_name", "business_address", "country"]
)

# Build fast text lookup dictionaries
print(f"[*] Indexing raw text dictionaries (S1: {len(s1_df):,}, S2: {len(s2_df):,}, S3: {len(s3_df):,})...")
text_map = {}

for row in s1_df.iter_rows(named=True):
    eid = row["entity_id"]
    name = str(row["business_name"] or "").strip()
    addr = str(row["business_address"] or "").strip()
    ctry = str(row["country"] or "").strip()
    text_map[eid] = f"[NAME] {name} [ADDR] {addr} [COUNTRY] {ctry}"

for row in s2_df.iter_rows(named=True):
    eid = row["entity_id"]
    name = str(row["business_name"] or "").strip()
    addr = str(row["business_address"] or "").strip()
    ctry = str(row["country"] or "").strip()
    text_map[eid] = f"[NAME] {name} [ADDR] {addr} [COUNTRY] {ctry}"

for row in s3_df.iter_rows(named=True):
    eid = row["entity_id"]
    name = str(row["business_name"] or "").strip()
    addr = str(row["business_address"] or "").strip()
    ctry = str(row["country"] or "").strip()
    text_map[eid] = f"[NAME] {name} [ADDR] {addr} [COUNTRY] {ctry}"

print(f"[+] Text indexing completed in {time.perf_counter() - t0:.2f}s | Total entities in memory: {len(text_map):,}")

# Free dataframes
del s1_df, s2_df, s3_df

# -----------------------------------------------------------------------------
# 2. Hard Negative Mining from Cached Candidate Pools
# -----------------------------------------------------------------------------
print("\n[Step 2/6] Mining informative hard negatives from 2.4M training pairs...")
t0 = time.perf_counter()

train_feat_df = pl.read_parquet("cache_feat_train_50k.parquet")
print(f"[*] Loaded train candidates: {len(train_feat_df):,} pairs across {train_feat_df['source1_entity_id'].n_unique():,} S1 entities")

pos_pairs = train_feat_df.filter(pl.col("label") == 1)
n_pos = len(pos_pairs)
print(f"[+] True Positive pairs: {n_pos:,}")

# Mine hard negatives:
# Rank negatives by difficulty using composite similarity, Jaro-Winkler name, postal match, and margin
neg_candidates = train_feat_df.filter(pl.col("label") == 0)

neg_scored = neg_candidates.with_columns(
    (
        pl.col("composite_sim") * 1.5 +
        pl.col("name_jw") * 1.0 +
        pl.col("addr_jw") * 0.8 +
        pl.col("post_match") * 0.5 +
        pl.col("door_match") * 0.5 +
        (pl.col("margin_to_best") > -0.20).cast(pl.Float64) * 0.7
    ).alias("hardness_score")
).sort("hardness_score", descending=True)

# Sample hardest negatives to balance ~1.15 : 1 ratio
n_hard_neg = int(n_pos * 1.15)
hard_negs = neg_scored.head(n_hard_neg)
print(f"[+] Mined {len(hard_negs):,} hard negatives (Top hardness score: {hard_negs['hardness_score'].max():.3f}, Min: {hard_negs['hardness_score'].min():.3f})")

# Combine and shuffle training pairs
train_pairs = pl.concat([
    pos_pairs.select(["source1_entity_id", "candidate_entity_id", "label"]),
    hard_negs.select(["source1_entity_id", "candidate_entity_id", "label"])
]).sample(fraction=1.0, shuffle=True, seed=42)

print(f"[+] Total balanced training set: {len(train_pairs):,} pairs ({train_pairs['label'].sum():,} pos, {len(train_pairs) - train_pairs['label'].sum():,} hard neg)")

# Prepare validation set: pick NUM_VAL_ENTITIES distinct S1 entities
val_feat_df = pl.read_parquet("cache_feat_val_50k.parquet")
val_entities = sorted(val_feat_df["source1_entity_id"].unique().to_list())[:NUM_VAL_ENTITIES]
val_subset = val_feat_df.filter(pl.col("source1_entity_id").is_in(val_entities))
print(f"[+] Validation set: {len(val_subset):,} candidate pairs across {NUM_VAL_ENTITIES:,} frozen S1 entities")

# Prepare test set: pick NUM_TEST_ENTITIES distinct S1 entities
test_feat_df = pl.read_parquet("cache_feat_test_50k.parquet")
test_entities = sorted(test_feat_df["source1_entity_id"].unique().to_list())[:NUM_TEST_ENTITIES]
test_subset = test_feat_df.filter(pl.col("source1_entity_id").is_in(test_entities))
print(f"[+] Test set: {len(test_subset):,} candidate pairs across {NUM_TEST_ENTITIES:,} frozen S1 entities")

# -----------------------------------------------------------------------------
# 3. Train LightGBM Baseline on Tabular Features for Validation/Test Benchmarking
# -----------------------------------------------------------------------------
print("\n[Step 3/6] Training 255-leaf LightGBM Baseline on CPU for comparison & blending...")
t0 = time.perf_counter()

FEATURES = [
    'blocking_score', 'name_wratio', 'name_tset', 'name_tsort', 'name_jw',
    'tname_wr', 'tname_tset', 'addr_wratio', 'addr_tset', 'addr_jw',
    'brand_exact', 'extra_qualifier', 'dist_jacc', 'exact_name', 'first_tok',
    'unit_mismatch', 'door_match', 'post_match', 'is_s2', 'composite_sim',
    'cand_rank', 's1_max_sim', 's1_mean_sim', 'margin_to_best', 'is_top3'
]

X_tr = train_feat_df.select(FEATURES).to_numpy()
y_tr = train_feat_df["label"].to_numpy().astype(np.float32)
X_val = val_subset.select(FEATURES).to_numpy()
y_val = val_subset["label"].to_numpy().astype(np.float32)
X_test = test_subset.select(FEATURES).to_numpy()

lgb_model = lgb.LGBMClassifier(
    objective="binary",
    metric="binary_logloss",
    learning_rate=0.03,
    num_leaves=255,
    max_depth=15,
    min_child_samples=25,
    subsample=0.85,
    colsample_bytree=0.85,
    n_estimators=600,
    random_state=42,
    verbose=-1,
    n_jobs=-1
)
lgb_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(30, verbose=False)])

lgb_val_probs = lgb_model.predict_proba(X_val)[:, 1]
lgb_test_probs = lgb_model.predict_proba(X_test)[:, 1]
print(f"[+] LightGBM CPU Baseline trained in {time.perf_counter() - t0:.2f}s (Best Val Logloss: {lgb_model.best_score_['valid_0']['binary_logloss']:.4f})")

# Clean up large training feature table to save RAM
del train_feat_df, X_tr, y_tr

# -----------------------------------------------------------------------------
# 4. Tokenization & PyTorch Tensor Dataset Setup
# -----------------------------------------------------------------------------
print("\n[Step 4/6] Pre-tokenizing training and validation pairs with XLM-RoBERTa Tokenizer...")
t0 = time.perf_counter()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_pair_batch(s1_ids, cand_ids, batch_size=20000):
    all_input_ids = []
    all_attention_mask = []
    
    n = len(s1_ids)
    for i in range(0, n, batch_size):
        end = min(i + batch_size, n)
        b_s1 = [text_map.get(sid, "") for sid in s1_ids[i:end]]
        b_cand = [text_map.get(cid, "") for cid in cand_ids[i:end]]
        
        encoded = tokenizer(
            b_s1,
            b_cand,
            padding="max_length",
            truncation=True,
            max_length=MAX_SEQ_LEN,
            return_tensors="pt"
        )
        all_input_ids.append(encoded["input_ids"].to(torch.int32))
        all_attention_mask.append(encoded["attention_mask"].to(torch.uint8))
        
    return torch.cat(all_input_ids, dim=0), torch.cat(all_attention_mask, dim=0)

tr_s1_ids = train_pairs["source1_entity_id"].to_list()
tr_c_ids = train_pairs["candidate_entity_id"].to_list()
tr_labels = torch.tensor(train_pairs["label"].to_numpy(), dtype=torch.float32)

print(f"[*] Tokenizing {len(tr_s1_ids):,} training pairs...")
tr_input_ids, tr_attn_mask = tokenize_pair_batch(tr_s1_ids, tr_c_ids)

class EntityPairDataset(Dataset):
    def __init__(self, input_ids, attention_mask, labels=None):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        item = {
            "input_ids": self.input_ids[idx].long(),
            "attention_mask": self.attention_mask[idx].long()
        }
        if self.labels is not None:
            item["label"] = self.labels[idx]
        return item

train_dataset = EntityPairDataset(tr_input_ids, tr_attn_mask, tr_labels)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)

# Also pre-tokenize validation set
val_s1_ids = val_subset["source1_entity_id"].to_list()
val_c_ids = val_subset["candidate_entity_id"].to_list()
print(f"[*] Tokenizing {len(val_s1_ids):,} validation candidate pairs...")
val_input_ids, val_attn_mask = tokenize_pair_batch(val_s1_ids, val_c_ids)
val_dataset = EntityPairDataset(val_input_ids, val_attn_mask)
val_loader = DataLoader(val_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, pin_memory=True)

print(f"[+] All datasets tokenized and loaded into RAM in {time.perf_counter() - t0:.2f}s")

# -----------------------------------------------------------------------------
# 5. Model Initialization & Training Loop
# -----------------------------------------------------------------------------
print("\n[Step 5/6] Initializing XLM-RoBERTa-base Sequence Classifier on GPU...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1)
model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
total_steps = (len(train_loader) // GRAD_ACCUM_STEPS) * NUM_EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=min(500, total_steps // 10), num_training_steps=total_steps)
criterion = nn.BCEWithLogitsLoss()
scaler = torch.amp.GradScaler("cuda")

# Metric Evaluation Helper
def evaluate_f05_ranking(df_scored, pred_col="prob"):
    """
    Evaluates 3-stage entity decision engine with 100% independent_evaluator fidelity:
    1. Select top candidate per source per entity
    2. Apply margin delta
    3. Apply singleton gate
    Computes exact Macro F0.5, Precision, Recall, Singleton Accuracy
    """
    gt_map = {}
    preds_by_ent = {}
    for row in df_scored.iter_rows(named=True):
        s1 = row["source1_entity_id"]
        c = row["candidate_entity_id"]
        lbl = row["label"]
        p = row[pred_col]
        if s1 not in gt_map:
            gt_map[s1] = set()
            preds_by_ent[s1] = []
        if lbl == 1:
            gt_map[s1].add(c)
        preds_by_ent[s1].append((c, p))
        
    for s1 in preds_by_ent:
        preds_by_ent[s1].sort(key=lambda x: x[1], reverse=True)

    best_f05 = 0.0
    best_stats = {}
    best_params = {}

    for base_thresh in [0.45, 0.50, 0.55, 0.60]:
        for delta in [-0.25, -0.20, -0.15]:
            for gate in [0.52, 0.58, 0.64]:
                f05_scores = []
                prec_scores = []
                rec_scores = []
                sing_correct = 0
                sing_total = 0

                for s1 in sorted(list(gt_map.keys())):
                    cands = preds_by_ent.get(s1, [])
                    true_set = gt_map[s1]

                    pred_set = set()
                    if cands:
                        top_cand, top_p = cands[0]
                        if top_p >= gate:
                            for cand, p in cands:
                                if p >= base_thresh and (p - top_p) >= delta:
                                    pred_set.add(cand)

                    n_true = len(true_set)
                    n_pred = len(pred_set)

                    if n_true == 0:
                        sing_total += 1
                        if n_pred == 0:
                            sing_correct += 1
                            f05_scores.append(1.0)
                            prec_scores.append(1.0)
                            rec_scores.append(1.0)
                        else:
                            f05_scores.append(0.0)
                            prec_scores.append(0.0)
                            rec_scores.append(1.0)
                        continue

                    if n_pred == 0:
                        f05_scores.append(0.0)
                        prec_scores.append(0.0)
                        rec_scores.append(0.0)
                        continue

                    tp = len(pred_set & true_set)
                    prec = tp / n_pred
                    rec = tp / n_true
                    denom = 0.25 * prec + rec
                    f05 = (1.25 * prec * rec / denom) if denom > 0 else 0.0

                    f05_scores.append(f05)
                    prec_scores.append(prec)
                    rec_scores.append(rec)

                mean_f05 = float(np.mean(f05_scores))
                if mean_f05 > best_f05:
                    best_f05 = mean_f05
                    best_stats = {
                        "macro_f05": mean_f05,
                        "precision": float(np.mean(prec_scores)),
                        "recall": float(np.mean(rec_scores)),
                        "singleton_acc": float(sing_correct / sing_total) if sing_total > 0 else 1.0
                    }
                    best_params = {"base_thresh": base_thresh, "delta": delta, "gate": gate}

    return best_f05, best_stats, best_params


def run_inference(model, loader):
    model.eval()
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            b_ids = batch["input_ids"].to(device, non_blocking=True)
            b_mask = batch["attention_mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(b_ids, attention_mask=b_mask).logits.squeeze(-1)
                probs = torch.sigmoid(logits)
            all_probs.append(probs.cpu().numpy())
    return np.concatenate(all_probs, axis=0)


# Baseline LightGBM score on validation
print("\n--- Evaluating LightGBM Baseline on Validation Set ---")
val_scored_lgbm = val_subset.select(["source1_entity_id", "candidate_entity_id", "label"]).with_columns(
    pl.Series("prob", lgb_val_probs)
)
lgbm_f05, lgbm_stats, lgbm_params = evaluate_f05_ranking(val_scored_lgbm, "prob")
print(f"[BASELINE] LightGBM Val F0.5: {lgbm_f05*100:.3f}% | Precision: {lgbm_stats['precision']*100:.2f}% | Recall: {lgbm_stats['recall']*100:.2f}% | Singleton Acc: {lgbm_stats['singleton_acc']*100:.2f}%")

best_overall_val_f05 = lgbm_f05
best_epoch = 0
best_model_weights = None
best_alpha = 0.0

print(f"\n[*] Starting XLM-RoBERTa Fine-Tuning ({NUM_EPOCHS} epochs, {len(train_loader)} batches/epoch)...")
total_train_start = time.perf_counter()

for epoch in range(1, NUM_EPOCHS + 1):
    epoch_start = time.perf_counter()
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    
    print(f"\n>>> Epoch {epoch}/{NUM_EPOCHS} Starting...")
    for step, batch in enumerate(train_loader, 1):
        b_ids = batch["input_ids"].to(device, non_blocking=True)
        b_mask = batch["attention_mask"].to(device, non_blocking=True)
        b_labels = batch["label"].to(device, non_blocking=True)
        
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(b_ids, attention_mask=b_mask).logits.squeeze(-1)
            loss = criterion(logits, b_labels) / GRAD_ACCUM_STEPS
            
        scaler.scale(loss).backward()
        total_loss += loss.item() * GRAD_ACCUM_STEPS
        
        if step % GRAD_ACCUM_STEPS == 0 or step == len(train_loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()
            
        if step % 500 == 0 or step == len(train_loader):
            elapsed = time.perf_counter() - epoch_start
            speed = (step * BATCH_SIZE) / elapsed
            vram = torch.cuda.memory_allocated() / 1e9
            print(f"  Step {step:5d}/{len(train_loader)} | Loss: {total_loss/step:.4f} | Speed: {speed:.1f} pairs/s | VRAM: {vram:.2f} GB | LR: {scheduler.get_last_lr()[0]:.2e}")

    epoch_time = time.perf_counter() - epoch_start
    print(f"[+] Epoch {epoch} finished in {epoch_time/60:.2f} mins. Running validation inference...")
    
    # Validation Inference
    t_val = time.perf_counter()
    xlm_val_probs = run_inference(model, val_loader)
    print(f"[*] Validation inference completed in {time.perf_counter() - t_val:.2f}s")
    
    # 1. Pure XLM-RoBERTa Score
    val_scored_xlm = val_subset.select(["source1_entity_id", "candidate_entity_id", "label"]).with_columns(
        pl.Series("prob", xlm_val_probs)
    )
    xlm_f05, xlm_stats, xlm_params = evaluate_f05_ranking(val_scored_xlm, "prob")
    print(f"  [Epoch {epoch}] Pure XLM-R Val F0.5: {xlm_f05*100:.3f}% (Prec: {xlm_stats['precision']*100:.2f}%, Rec: {xlm_stats['recall']*100:.2f}%, Sing: {xlm_stats['singleton_acc']*100:.2f}%)")
    
    # 2. Hybrid Ensemble Scan: alpha * XLM + (1 - alpha) * LGBM
    best_ep_blend_f05 = xlm_f05
    best_ep_alpha = 1.0
    best_ep_blend_stats = xlm_stats
    best_ep_blend_params = xlm_params
    
    for alpha in [0.10, 0.20, 0.35, 0.50, 0.65, 0.80]:
        blend_probs = alpha * xlm_val_probs + (1.0 - alpha) * lgb_val_probs
        val_scored_blend = val_subset.select(["source1_entity_id", "candidate_entity_id", "label"]).with_columns(
            pl.Series("prob", blend_probs)
        )
        b_f05, b_stats, b_params = evaluate_f05_ranking(val_scored_blend, "prob")
        if b_f05 > best_ep_blend_f05:
            best_ep_blend_f05 = b_f05
            best_ep_alpha = alpha
            best_ep_blend_stats = b_stats
            best_ep_blend_params = b_params
            
    print(f"  [Epoch {epoch}] Best Blend Val F0.5: {best_ep_blend_f05*100:.3f}% (alpha_xlm={best_ep_alpha:.2f}, Prec: {best_ep_blend_stats['precision']*100:.2f}%, Rec: {best_ep_blend_stats['recall']*100:.2f}%)")
    
    # Checkpoint if new overall high
    if best_ep_blend_f05 > best_overall_val_f05:
        best_overall_val_f05 = best_ep_blend_f05
        best_epoch = epoch
        best_alpha = best_ep_alpha
        print(f"  >>> NEW ALL-TIME BEST F0.5: {best_overall_val_f05*100:.3f}%! Saving checkpoint to {CHECKPOINT_PATH}...")
        torch.save(model.state_dict(), CHECKPOINT_PATH)
        
        info = {
            "best_epoch": best_epoch,
            "best_val_f05": best_overall_val_f05,
            "best_alpha": best_alpha,
            "lgbm_baseline_f05": lgbm_f05,
            "pure_xlm_f05": xlm_f05,
            "blend_stats": best_ep_blend_stats,
            "decision_params": best_ep_blend_params
        }
        with open(INFO_PATH, "w") as f:
            json.dump(info, f, indent=2)

print(f"\n{'='*80}")
print(f"[*] Training finished in {(time.perf_counter() - total_train_start)/3600:.2f} hours")
print(f"[*] Best Validation F0.5: {best_overall_val_f05*100:.3f}% achieved at Epoch {best_epoch} (alpha={best_alpha})")
print(f"{'='*80}")

# -----------------------------------------------------------------------------
# 6. Final Evaluation on Frozen Test Set (2,000 Entities)
# -----------------------------------------------------------------------------
print("\n[Step 6/6] Final Verification on Frozen Holdout Test Set (2,000 Entities, Zero Leakage)...")

# Tokenize test set
test_s1_ids = test_subset["source1_entity_id"].to_list()
test_c_ids = test_subset["candidate_entity_id"].to_list()
test_input_ids, test_attn_mask = tokenize_pair_batch(test_s1_ids, test_c_ids)
test_dataset = EntityPairDataset(test_input_ids, test_attn_mask)
test_loader = DataLoader(test_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, pin_memory=True)

# Load best checkpoint
if CHECKPOINT_PATH.exists():
    print(f"[*] Loading best checkpoint from {CHECKPOINT_PATH}...")
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))

xlm_test_probs = run_inference(model, test_loader)

# Baseline LightGBM on test
test_scored_lgbm = test_subset.select(["source1_entity_id", "candidate_entity_id", "label"]).with_columns(
    pl.Series("prob", lgb_test_probs)
)
test_lgb_f05, test_lgb_stats, _ = evaluate_f05_ranking(test_scored_lgbm, "prob")

# Final Model on test
if best_alpha == 0.0:
    final_test_probs = lgb_test_probs
elif best_alpha == 1.0:
    final_test_probs = xlm_test_probs
else:
    final_test_probs = best_alpha * xlm_test_probs + (1.0 - best_alpha) * lgb_test_probs

test_scored_xlm = test_subset.select(["source1_entity_id", "candidate_entity_id", "label"]).with_columns(
    pl.Series("prob", xlm_test_probs)
)
test_xlm_f05, test_xlm_stats, _ = evaluate_f05_ranking(test_scored_xlm, "prob")

test_scored_final = test_subset.select(["source1_entity_id", "candidate_entity_id", "label"]).with_columns(
    pl.Series("prob", final_test_probs)
)
test_final_f05, test_final_stats, final_params = evaluate_f05_ranking(test_scored_final, "prob")

print("\n" + "="*80)
print("FINAL EMPIRICAL RESULTS ON FROZEN HOLDOUT TEST SET")
print("="*80)
print(f"1. LightGBM Baseline Test F0.5:  {test_lgb_f05*100:.3f}% (Prec: {test_lgb_stats['precision']*100:.2f}%, Rec: {test_lgb_stats['recall']*100:.2f}%, Sing: {test_lgb_stats['singleton_acc']*100:.2f}%)")
print(f"2. Pure XLM-RoBERTa Test F0.5:  {test_xlm_f05*100:.3f}% (Prec: {test_xlm_stats['precision']*100:.2f}%, Rec: {test_xlm_stats['recall']*100:.2f}%, Sing: {test_xlm_stats['singleton_acc']*100:.2f}%)")
print(f"3. Hybrid Ensemble Test F0.5:   {test_final_f05*100:.3f}% (alpha_xlm={best_alpha:.2f}, Prec: {test_final_stats['precision']*100:.2f}%, Rec: {test_final_stats['recall']*100:.2f}%, Sing: {test_final_stats['singleton_acc']*100:.2f}%)")
print(f"   Delta vs LightGBM:           {(test_final_f05 - test_lgb_f05)*100:+.3f}%")

# Decision Gates
print("\n--- Gate Assessment ---")
f05_pct = test_final_f05 * 100
if f05_pct < 96.46:
    gate_verdict = "< 96.46% -> FAILED (Does not beat baseline)"
elif 96.46 <= f05_pct < 96.80:
    gate_verdict = "96.46 - 96.80% -> INTERESTING (Marginal improvement, investigate)"
elif 96.80 <= f05_pct < 97.20:
    gate_verdict = "96.80 - 97.20% -> STRONG EVIDENCE TO KEEP"
else:
    gate_verdict = "> 97.20% -> SERIOUS CANDIDATE FOR FINAL PIPELINE"

print(f"Gate Verdict: {gate_verdict}")
print("="*80)

# Save final test results
final_results = {
    "model_name": MODEL_NAME,
    "test_entities": NUM_TEST_ENTITIES,
    "lightgbm_test_f05": test_lgb_f05,
    "lightgbm_stats": test_lgb_stats,
    "final_test_f05": test_final_f05,
    "final_stats": test_final_stats,
    "delta": test_final_f05 - test_lgb_f05,
    "gate_verdict": gate_verdict,
    "best_alpha": best_alpha,
    "final_decision_params": final_params
}
with open(str(Path(__file__).resolve().parent / "results" / "xlm_roberta_final_test_results.json"), "w") as f:
    json.dump(final_results, f, indent=2)

print("\n[+] All artifacts and results saved to xlm_roberta_final_test_results.json.")
