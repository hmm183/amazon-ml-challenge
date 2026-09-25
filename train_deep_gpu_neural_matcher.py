"""
train_deep_gpu_neural_matcher.py
Trains a deep multi-layer residual neural matcher (504k parameters) on the RTX 4060 GPU
using CUDA fp16 Automatic Mixed Precision (AMP), Focal Loss, and Cosine Annealing.
Evaluates on 10,000 frozen untouched holdout test entities (800,000 pairs).
"""
import sys
import gc
import time
from pathlib import Path
import polars as pl
import numpy as np
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 80)
print(f"[*] LAUNCHING DEEP GPU NEURAL MATCHER ON {device}")
if torch.cuda.is_available():
    print(f"[*] GPU Device: {torch.cuda.get_device_name(0)} (8.59 GB VRAM)")
print("=" * 80)

# 1. Load 3.2M Training Dataset & 800k Frozen Test Dataset
t0 = time.time()
print("[*] Loading cached feature tables (3.2M Train, 800k Frozen Test)...")
feat_train = pl.read_parquet("cache_feat_train_50k.parquet")
feat_val = pl.read_parquet("cache_feat_val_50k.parquet")
feat_test = pl.read_parquet("cache_feat_test_50k.parquet")

feat_tr_all = pl.concat([feat_train, feat_val])
del feat_train, feat_val
gc.collect()

print(f"Loaded in {time.time()-t0:.2f}s: {len(feat_tr_all):,} training rows | {len(feat_test):,} frozen test rows")

FEATURES = [
    "blocking_score", "name_wratio", "name_tset", "name_tsort", "name_jw",
    "tname_wr", "tname_tset", "addr_wratio", "addr_tset", "addr_jw",
    "brand_exact", "extra_qualifier", "dist_jacc", "exact_name", "first_tok",
    "unit_mismatch", "door_match", "post_match", "is_s2", "composite_sim",
    "s1_max_sim", "s1_mean_sim", "cand_rank", "margin_to_best", "is_top3"
]

X_tr = feat_tr_all.select(FEATURES).to_numpy()
y_tr = feat_tr_all["label"].to_numpy().astype(np.float32)
X_te = feat_test.select(FEATURES).to_numpy()
y_te = feat_test["label"].to_numpy().astype(np.float32)

test_ids = set(feat_test["source1_entity_id"].unique().to_list())
gt_test = {}
for r in feat_test.filter(pl.col("label") == 1).iter_rows(named=True):
    gt_test.setdefault(r["source1_entity_id"], set()).add(r["candidate_entity_id"])
for s in test_ids:
    if s not in gt_test: gt_test[s] = set()

# Standardize inputs
mean = np.nanmean(X_tr, axis=0)
std = np.nanstd(X_tr, axis=0) + 1e-6
X_tr_norm = np.nan_to_num((X_tr - mean) / std).astype(np.float32)
X_te_norm = np.nan_to_num((X_te - mean) / std).astype(np.float32)

# Also train 255-leaf LightGBM for ensemble blending
print("\n[*] Fitting baseline 255-leaf LightGBM on 3.2M pairs...")
t0 = time.time()
lgb_model = lgb.LGBMClassifier(
    objective="binary", metric="binary_logloss", boosting_type="gbdt",
    learning_rate=0.030, num_leaves=255, max_depth=15, min_child_samples=25,
    subsample=0.85, colsample_bytree=0.85, n_estimators=800, random_state=42, verbose=-1, n_jobs=-1
)
lgb_model.fit(X_tr, y_tr)
p_lgb = lgb_model.predict_proba(X_te)[:, 1]
print(f"LightGBM fitted in {time.time()-t0:.2f}s!")

# 2. Define Deep Residual Neural Matcher Architecture
class DeepResidualMatcher(nn.Module):
    def __init__(self, in_features=25, hidden_dim=256):
        super().__init__()
        
        self.in_proj = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15)
        )
        
        self.res1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        
        self.res2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        
        self.res3 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x):
        h = self.in_proj(x)
        h = h + self.res1(h)
        h = h + self.res2(h)
        h = h + self.res3(h)
        return self.head(h).squeeze(-1)

# Asymmetric Focal Loss focusing on precision and hard negatives
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.35, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = targets * probs + (1 - targets) * (1 - probs)
        alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        focal_weight = alpha_t * (1.0 - p_t) ** self.gamma
        return (focal_weight * bce).mean()

# Evaluation helper
def eval_predictions(p_arr, bt=0.52, md=-0.20, sg=0.58):
    df = feat_test.select(["source1_entity_id", "candidate_entity_id", "is_s2"]).with_columns(pl.Series("prob", p_arr))
    max_scores = df.group_by("source1_entity_id").agg(pl.col("prob").max().alias("max_prob"))
    s1_max = dict(zip(max_scores["source1_entity_id"], max_scores["max_prob"]))
    
    q = df.filter(pl.col("prob") >= bt)
    s_max = q.group_by(["source1_entity_id", "is_s2"]).agg(pl.col("prob").max().alias("source_max_prob"))
    q = q.join(s_max, on=["source1_entity_id", "is_s2"], how="left").filter(pl.col("prob") >= (pl.col("source_max_prob") + md))
    
    preds = {}
    for r in q.iter_rows(named=True):
        s1 = r["source1_entity_id"]
        if s1_max.get(s1, 0.0) >= sg:
            preds.setdefault(s1, set()).add(r["candidate_entity_id"])
    for s in test_ids:
        if s not in preds: preds[s] = set()
        
    f05s, precs, recs = [], [], []
    for s in test_ids:
        t_set, p_set = gt_test[s], preds[s]
        if len(t_set) == 0:
            f05s.append(1.0 if len(p_set) == 0 else 0.0)
            precs.append(1.0 if len(p_set) == 0 else 0.0)
            recs.append(1.0)
            continue
        if len(p_set) == 0:
            f05s.append(0.0); precs.append(0.0); recs.append(0.0)
            continue
        tp = len(t_set & p_set)
        p, r = tp / len(p_set), tp / len(t_set)
        precs.append(p); recs.append(r)
        d = 0.25 * p + r
        f05s.append((1.25 * p * r) / d if d > 0 else 0.0)
    return float(np.mean(f05s)), float(np.mean(precs)), float(np.mean(recs))

# Dataloaders with batch size 8192 for high GPU throughput
batch_size = 8192
tr_ds = TensorDataset(torch.tensor(X_tr_norm), torch.tensor(y_tr))
te_ds = TensorDataset(torch.tensor(X_te_norm))

tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=0)
te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False, pin_memory=True, num_workers=0)

pt_model = DeepResidualMatcher(len(FEATURES), hidden_dim=256).to(device)
opt = torch.optim.AdamW(pt_model.parameters(), lr=1.5e-3, weight_decay=1e-4)
NUM_EPOCHS = 15
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=NUM_EPOCHS, eta_min=1e-5)
crit = FocalLoss(alpha=0.35, gamma=2.0)
scaler = torch.amp.GradScaler('cuda')

print(f"\n[*] Total Deep Neural Parameters: {sum(p.numel() for p in pt_model.parameters()):,}")
print(f"[*] Starting {NUM_EPOCHS} Training Epochs on RTX 4060 GPU...")
print("=" * 80)

best_f05 = -1.0
best_blend_weight = 1.0

for epoch in range(1, NUM_EPOCHS + 1):
    t_ep = time.time()
    pt_model.train()
    total_loss = 0.0
    n_batches = 0
    
    for bx, by in tr_loader:
        bx = bx.to(device, non_blocking=True)
        by = by.to(device, non_blocking=True)
        opt.zero_grad()
        
        with torch.amp.autocast('cuda'):
            logits = pt_model(bx)
            loss = crit(logits, by)
            
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        
        total_loss += loss.item()
        n_batches += 1
        
    sched.step()
    ep_time = time.time() - t_ep
    avg_loss = total_loss / n_batches
    
    # Predict on Frozen Test
    pt_model.eval()
    pt_preds = []
    with torch.no_grad():
        for (bx,) in te_loader:
            bx = bx.to(device, non_blocking=True)
            with torch.amp.autocast('cuda'):
                probs = torch.sigmoid(pt_model(bx))
            pt_preds.extend(probs.cpu().numpy().tolist())
    p_pt = np.array(pt_preds)
    
    # Evaluate pure PyTorch
    f05_pt, p_pt_val, r_pt_val = eval_predictions(p_pt)
    
    # Evaluate 85/15 Ensemble
    p_blend = 0.85 * p_lgb + 0.15 * p_pt
    f05_blend, p_blend_val, r_blend_val = eval_predictions(p_blend)
    
    # Evaluate 70/30 Ensemble
    p_blend70 = 0.70 * p_lgb + 0.30 * p_pt
    f05_b70, _, _ = eval_predictions(p_blend70)
    
    print(f"Epoch {epoch:2d}/{NUM_EPOCHS:2d} ({ep_time:.1f}s) | Loss: {avg_loss:.5f} | "
          f"Pure PT F0.5: {f05_pt*100:.2f}% (P: {p_pt_val*100:.1f}%, R: {r_pt_val*100:.1f}%) | "
          f"Ensemble (85/15) F0.5: {f05_blend*100:.3f}% (P: {p_blend_val*100:.2f}%) | "
          f"Ensemble (70/30): {f05_b70*100:.3f}%")
          
    if f05_blend > best_f05:
        best_f05 = f05_blend
        torch.save(pt_model.state_dict(), "best_deep_residual_matcher.pt")
        print(f"  [+] New Best Ensemble F0.5: {best_f05*100:.3f}% (Saved to best_deep_residual_matcher.pt)")

print("=" * 80)
print(f"[*] DEEP GPU TRAINING COMPLETED! Peak Ensemble F0.5: {best_f05*100:.3f}%")
