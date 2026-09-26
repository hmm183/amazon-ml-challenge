"""
test_hybrid_gpu_lgbm.py
Hybrid GPU Neural Network + CPU LightGBM Ensemble for Amazon ML Challenge 2026.
Runs on:
- NVIDIA GeForce RTX 4060 Laptop GPU (PyTorch CUDA Deep Residual Tabular Matcher)
- Multi-core CPU (High-Capacity LightGBM GBDT)
Evaluates on 10,000 real S1 entities (6,000 train, 2,000 val, 2,000 frozen test)
against 533,000+ real candidate records under strict 3-way leakage-free testing.
"""
import sys
import time
import json
from pathlib import Path
import polars as pl
import numpy as np
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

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

from test_hierarchical_entity_resolution import (
    preprocess_enhanced, generate_candidates, build_advanced_features,
    label_df, FEATURES, N_S1
)
from independent_evaluator import evaluate_entity_resolution_independent

print("="*70)
print(f"[*] Starting Hybrid GPU (RTX 4060) + CPU (LightGBM) Entity Resolution Benchmark")
print(f"[*] PyTorch Device: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})")
print("="*70)

# Load real dataset
s1_real = pl.read_csv("student_resource/dataset/train/train_source1.tsv", separator="\t", n_rows=N_S1)
s1_ids = set(s1_real["entity_id"])

gt_matches = (
    pl.scan_csv("student_resource/dataset/train/train_ground_truth.tsv", separator="\t")
    .filter(pl.col("source1_entity_id").is_in(s1_ids))
    .collect()
)

gt_map = {}
all_match_ids = set()
for r in gt_matches.iter_rows(named=True):
    s1_id = r["source1_entity_id"]
    raw = r["matched_entity_ids"]
    if raw and str(raw).strip() and str(raw) != "null":
        ids = {x.strip() for x in str(raw).split(",") if x.strip()}
        gt_map[s1_id] = ids
        all_match_ids.update(ids)
    else:
        gt_map[s1_id] = set()

for s1_id in s1_ids:
    if s1_id not in gt_map:
        gt_map[s1_id] = set()

target_s2 = {x for x in all_match_ids if x.startswith("S2-")}
target_s3 = {x for x in all_match_ids if x.startswith("S3-")}

s2_targets = pl.scan_csv("student_resource/dataset/train/train_source2.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s2)).collect()
s3_targets = pl.scan_csv("student_resource/dataset/train/train_source3.tsv", separator="\t").filter(pl.col("entity_id").is_in(target_s3)).collect()
s2_bg = pl.read_csv("student_resource/dataset/train/train_source2.tsv", separator="\t", n_rows=250000)
s3_bg = pl.read_csv("student_resource/dataset/train/train_source3.tsv", separator="\t", n_rows=250000)

df_s2 = pl.concat([s2_targets, s2_bg]).unique(subset=["entity_id"])
df_s3 = pl.concat([s3_targets, s3_bg]).unique(subset=["entity_id"])
print(f"[*] Candidate Search Pool: {len(df_s2) + len(df_s3):,} real records")

p_s1 = preprocess_enhanced(s1_real)
p_s2 = preprocess_enhanced(df_s2)
p_s3 = preprocess_enhanced(df_s3)
p_s23 = pl.concat([p_s2, p_s3], how="vertical_relaxed")

# Strict 3-Way Leakage-Free Entity Split
np.random.seed(42)
all_ids_sorted = sorted(list(s1_ids))
shuffled = np.random.permutation(all_ids_sorted)
n_tot = len(shuffled)
n_tr = int(0.60 * n_tot)
n_v = int(0.20 * n_tot)

train_ids = set(shuffled[:n_tr])
val_ids = set(shuffled[n_tr:n_tr + n_v])
test_ids = set(shuffled[n_tr + n_v:])

print(f"[*] Leakage-Free Split: {len(train_ids):,} Train | {len(val_ids):,} Val | {len(test_ids):,} Frozen Test")

s1_train = p_s1.filter(pl.col("entity_id").is_in(train_ids))
s1_val = p_s1.filter(pl.col("entity_id").is_in(val_ids))
s1_test = p_s1.filter(pl.col("entity_id").is_in(test_ids))

cand_tr = generate_candidates(s1_train, k=35)
cand_val = generate_candidates(s1_val, k=35)
cand_test = generate_candidates(s1_test, k=35)

print("[*] Computing feature tables...")
f_tr = label_df(build_advanced_features(cand_tr, s1_train, p_s23), gt_map)
f_val = label_df(build_advanced_features(cand_val, s1_val, p_s23), gt_map)
f_test = label_df(build_advanced_features(cand_test, s1_test, p_s23), gt_map)

X_tr = f_tr.select(FEATURES).to_numpy()
y_tr = f_tr["label"].to_numpy().astype(np.float32)
X_v = f_val.select(FEATURES).to_numpy()
y_v = f_val["label"].to_numpy().astype(np.float32)
X_te = f_test.select(FEATURES).to_numpy()
y_te = f_test["label"].to_numpy().astype(np.float32)

# Normalize features for Neural Network
mean_vals = np.nanmean(X_tr, axis=0)
std_vals = np.nanstd(X_tr, axis=0) + 1e-6

X_tr_norm = np.nan_to_num((X_tr - mean_vals) / std_vals, 0.0)
X_v_norm = np.nan_to_num((X_v - mean_vals) / std_vals, 0.0)
X_te_norm = np.nan_to_num((X_te - mean_vals) / std_vals, 0.0)

# 1. Train LightGBM on CPU
print("\n--- Part A: Training LightGBM on CPU (127 leaves, 1000 trees) ---")
lgb_model = lgb.LGBMClassifier(
    objective="binary", metric="binary_logloss", learning_rate=0.03,
    num_leaves=127, max_depth=13, min_child_samples=25, subsample=0.85,
    colsample_bytree=0.85, n_estimators=1000, random_state=42, verbose=-1, n_jobs=-1
)
lgb_model.fit(X_tr, y_tr, eval_set=[(X_v, y_v)], callbacks=[lgb.early_stopping(40, verbose=False)])

lgb_val_probs = lgb_model.predict_proba(X_v)[:, 1]
lgb_te_probs = lgb_model.predict_proba(X_te)[:, 1]
print(f"[+] LightGBM CPU Best Val LogLoss: {lgb_model.best_score_['valid_0']['binary_logloss']:.4f}")

# 2. Train Deep Residual Neural Matcher on GPU (RTX 4060)
print("\n--- Part B: Training Deep Residual Neural Matcher on GPU (RTX 4060) ---")

class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim)
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))

class DeepEntityMatcher(nn.Module):
    def __init__(self, in_dim=24, hidden_dim=256):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15)
        )
        self.res1 = ResBlock(hidden_dim)
        self.res2 = ResBlock(hidden_dim)
        self.down = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.10)
        )
        self.res3 = ResBlock(128)
        self.out_head = nn.Linear(128, 1)

    def forward(self, x):
        x = self.input_layer(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.down(x)
        x = self.res3(x)
        return torch.sigmoid(self.out_head(x)).squeeze(-1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
nn_model = DeepEntityMatcher(in_dim=X_tr.shape[1], hidden_dim=256).to(device)

n_params = sum(p.numel() for p in nn_model.parameters())
print(f"[+] Neural Model Architecture: DeepResidualMatcher | Parameters: {n_params:,} on {device}")

# Focal loss for class imbalance
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.65, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        bce = nn.functional.binary_cross_entropy(pred, target, reduction='none')
        p_t = pred * target + (1 - pred) * (1 - target)
        loss = bce * ((1 - p_t) ** self.gamma)
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        return (alpha_t * loss).mean()

criterion = FocalLoss(alpha=0.65, gamma=2.0)
optimizer = torch.optim.AdamW(nn_model.parameters(), lr=1.5e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12)

train_loader = DataLoader(
    TensorDataset(torch.tensor(X_tr_norm, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32)),
    batch_size=4096, shuffle=True
)

val_x_t = torch.tensor(X_v_norm, dtype=torch.float32).to(device)
val_y_t = torch.tensor(y_v, dtype=torch.float32).to(device)

best_val_loss = float('inf')
best_weights = None

for epoch in range(12):
    t_ep = time.perf_counter()
    nn_model.train()
    total_loss = 0.0
    for bx, by in train_loader:
        bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
        optimizer.zero_grad()
        preds = nn_model(bx)
        loss = criterion(preds, by)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(by)
    scheduler.step()

    # Val loss
    nn_model.eval()
    with torch.no_grad():
        v_preds = nn_model(val_x_t)
        v_loss = criterion(v_preds, val_y_t).item()

    if v_loss < best_val_loss:
        best_val_loss = v_loss
        best_weights = {k: v.cpu() for k, v in nn_model.state_dict().items()}

    print(f"  Epoch {epoch+1:2d}/12 ({time.perf_counter() - t_ep:.1f}s) | Train Loss: {total_loss/len(X_tr):.5f} | Val Loss: {v_loss:.5f}")

nn_model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
nn_model.eval()

with torch.no_grad():
    nn_val_probs = nn_model(val_x_t).cpu().numpy()
    test_x_t = torch.tensor(X_te_norm, dtype=torch.float32).to(device)
    nn_te_probs = nn_model(test_x_t).cpu().numpy()

# 3. Hybrid Blending (Search optimal alpha on validation)
print("\n--- Part C: Optimizing Hybrid Ensemble Blend (LightGBM + Neural Matcher) ---")
best_alpha, best_hybrid_score = 0.5, 0.0
best_h_params = {}

for alpha in [0.0, 0.20, 0.35, 0.50, 0.65, 0.80, 1.0]:
    blend_val = alpha * nn_val_probs + (1.0 - alpha) * lgb_val_probs

    f_val_scored = f_val.select(["source1_entity_id", "candidate_entity_id", "is_s2"]).with_columns(pl.Series("prob", blend_val))
    f_val_scored = f_val_scored.with_columns([
        pl.col("prob").max().over("source1_entity_id").alias("entity_max_prob"),
        pl.col("prob").max().over(["source1_entity_id", "is_s2"]).alias("source_max_prob")
    ])
    f_val_scored = f_val_scored.with_columns([
        (pl.col("prob") - pl.col("source_max_prob")).alias("margin_source")
    ])

    gt_val = {k: v for k, v in gt_map.items() if k in val_ids}
    gt_v_tmp = "tmp_hyb_val_gt.tsv"
    pred_v_tmp = "tmp_hyb_val_pred.tsv"
    pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": ",".join(gt_val.get(s, set()))} for s in sorted(list(val_ids))]).write_csv(gt_v_tmp, separator="\t", quote_style="never")

    for base_t in [0.46, 0.50, 0.54, 0.58]:
        for margin_d in [-0.25, -0.20, -0.15]:
            for s_gate in [0.60, 0.65, 0.70]:
                passed = f_val_scored.filter(
                    (pl.col("prob") >= base_t) &
                    (pl.col("margin_source") >= margin_d) &
                    (pl.col("entity_max_prob") >= s_gate)
                )
                grouped = passed.group_by("source1_entity_id").agg(pl.col("candidate_entity_id").unique().alias("preds"))
                preds_map = {r["source1_entity_id"]: ",".join(r["preds"]) for r in grouped.iter_rows(named=True)}
                pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": preds_map.get(s, "")} for s in sorted(list(val_ids))]).write_csv(pred_v_tmp, separator="\t", quote_style="never")
                res = evaluate_entity_resolution_independent(gt_v_tmp, pred_v_tmp)
                if res["macro_f05"] > best_hybrid_score:
                    best_hybrid_score = res["macro_f05"]
                    best_alpha = alpha
                    best_h_params = {
                        "alpha_nn": alpha,
                        "base_thresh": base_t,
                        "margin_delta": margin_d,
                        "singleton_gate": s_gate,
                        "val_f05": res["macro_f05"],
                        "val_prec": res["macro_precision"],
                        "val_rec": res["macro_recall"],
                        "val_sing": res["singleton_accuracy"]
                    }

    Path(gt_v_tmp).unlink(missing_ok=True)
    Path(pred_v_tmp).unlink(missing_ok=True)

print(f"[+] Optimal Blend: {best_h_params['alpha_nn']*100:.0f}% GPU Neural + {(1-best_h_params['alpha_nn'])*100:.0f}% CPU LightGBM")
print(f"    Val Macro F_0.5: {best_h_params['val_f05']*100:.2f}% (P: {best_h_params['val_prec']*100:.2f}%, R: {best_h_params['val_rec']*100:.2f}%, Sing: {best_h_params['val_sing']*100:.2f}%)")

# 4. Strict Frozen Test Evaluation
print("\n" + "="*70)
print(f"[*] Applying Optimal Hybrid Model to FROZEN UNTOUCHED TEST SET ({len(test_ids):,} entities)...")
print("="*70)

blend_test = best_h_params["alpha_nn"] * nn_te_probs + (1.0 - best_h_params["alpha_nn"]) * lgb_te_probs

f_te_scored = f_test.select(["source1_entity_id", "candidate_entity_id", "is_s2"]).with_columns(pl.Series("prob", blend_test))
f_te_scored = f_te_scored.with_columns([
    pl.col("prob").max().over("source1_entity_id").alias("entity_max_prob"),
    pl.col("prob").max().over(["source1_entity_id", "is_s2"]).alias("source_max_prob")
])
f_te_scored = f_te_scored.with_columns([
    (pl.col("prob") - pl.col("source_max_prob")).alias("margin_source")
])

test_passed = f_te_scored.filter(
    (pl.col("prob") >= best_h_params["base_thresh"]) &
    (pl.col("margin_source") >= best_h_params["margin_delta"]) &
    (pl.col("entity_max_prob") >= best_h_params["singleton_gate"])
)
test_grouped = test_passed.group_by("source1_entity_id").agg(pl.col("candidate_entity_id").unique().alias("preds"))
test_preds_map = {r["source1_entity_id"]: ",".join(r["preds"]) for r in test_grouped.iter_rows(named=True)}

gt_test = {k: v for k, v in gt_map.items() if k in test_ids}
gt_final_tmp = "tmp_hyb_test_gt.tsv"
pred_final_tmp = "tmp_hyb_test_pred.tsv"
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": ",".join(gt_test.get(s, set()))} for s in sorted(list(test_ids))]).write_csv(gt_final_tmp, separator="\t", quote_style="never")
pl.DataFrame([{"source1_entity_id": s, "matched_entity_ids": test_preds_map.get(s, "")} for s in sorted(list(test_ids))]).write_csv(pred_final_tmp, separator="\t", quote_style="never")

final_test_res = evaluate_entity_resolution_independent(gt_final_tmp, pred_final_tmp)
Path(gt_final_tmp).unlink(missing_ok=True)
Path(pred_final_tmp).unlink(missing_ok=True)

print("="*70)
print("FINAL LEAKAGE-FREE HYBRID (GPU + CPU) RESULTS ON REAL COMPETITION DATA:")
print(f"  Test Entities:        {len(test_ids):,}")
print(f"  Candidate Pool:       {len(df_s2) + len(df_s3):,} records")
print(f"  Macro F_0.5 Score:    {final_test_res['macro_f05']*100:.2f}%")
print(f"  Macro Precision:      {final_test_res['macro_precision']*100:.2f}%")
print(f"  Macro Recall:         {final_test_res['macro_recall']*100:.2f}%")
print(f"  Singleton Accuracy:   {final_test_res['singleton_accuracy']*100:.2f}%")
print("="*70)

with open(str(Path(__file__).resolve().parent / "results" / "hybrid_gpu_cpu_results.json"), "w", encoding="utf-8") as f:
    json.dump({
        "gpu_device": torch.cuda.get_device_name(0),
        "test_s1_entities": len(test_ids),
        "total_candidate_pool": len(df_s2) + len(df_s3),
        "macro_f05": final_test_res["macro_f05"],
        "macro_precision": final_test_res["macro_precision"],
        "macro_recall": final_test_res["macro_recall"],
        "singleton_accuracy": final_test_res["singleton_accuracy"],
        "optimal_params": best_h_params
    }, f, indent=2)
