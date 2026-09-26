"""
tune_blend_and_thresholds.py
Evaluates different model blend weights and fine-grained decision boundaries
using the precomputed cached feature tables.
"""
import polars as pl
import numpy as np
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

FEATURES = [
    "blocking_score", "name_wratio", "name_tset", "name_tsort", "name_jw",
    "tname_wr", "tname_tset", "addr_wratio", "addr_tset", "addr_jw",
    "brand_exact", "extra_qualifier", "dist_jacc", "exact_name", "first_tok",
    "unit_mismatch", "door_match", "post_match", "is_s2", "composite_sim",
    "s1_max_sim", "s1_mean_sim", "cand_rank", "margin_to_best", "is_top3"
]

print("[*] Reading cached feature tables...")
feat_train = pl.read_parquet("cache_feat_train_50k.parquet")
feat_val = pl.read_parquet("cache_feat_val_50k.parquet")
feat_test = pl.read_parquet("cache_feat_test_50k.parquet")

X_tr = feat_train.select(FEATURES).to_numpy()
y_tr = feat_train["label"].to_numpy()
X_va = feat_val.select(FEATURES).to_numpy()
y_va = feat_val["label"].to_numpy()
X_te = feat_test.select(FEATURES).to_numpy()
y_te = feat_test["label"].to_numpy()

val_ids = set(feat_val["source1_entity_id"].unique().to_list())
test_ids = set(feat_test["source1_entity_id"].unique().to_list())

# Ground truth map
gt_val = {}
for r in feat_val.filter(pl.col("label") == 1).iter_rows(named=True):
    gt_val.setdefault(r["source1_entity_id"], set()).add(r["candidate_entity_id"])
for s in val_ids:
    if s not in gt_val: gt_val[s] = set()

gt_test = {}
for r in feat_test.filter(pl.col("label") == 1).iter_rows(named=True):
    gt_test.setdefault(r["source1_entity_id"], set()).add(r["candidate_entity_id"])
for s in test_ids:
    if s not in gt_test: gt_test[s] = set()

# Fit LightGBM
print("[*] Fitting LightGBM...")
lgb_model = lgb.LGBMClassifier(
    objective="binary", metric="binary_logloss", boosting_type="gbdt",
    learning_rate=0.035, num_leaves=127, max_depth=13, min_child_samples=30,
    subsample=0.85, colsample_bytree=0.85, n_estimators=600, random_state=42, verbose=-1, n_jobs=-1
)
lgb_model.fit(X_tr, y_tr)
p_lgb_va = lgb_model.predict_proba(X_va)[:, 1]
p_lgb_te = lgb_model.predict_proba(X_te)[:, 1]

# Fast PyTorch GPU Ranker
class DeepResidualMatcher(nn.Module):
    def __init__(self, in_features, hidden_dim=128):
        super().__init__()
        self.in_proj = nn.Linear(in_features, hidden_dim)
        self.block1 = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.block2 = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))

    def forward(self, x):
        h = self.in_proj(x)
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.head(h).squeeze(-1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[*] Training PyTorch on {device}...")
mean = np.nanmean(X_tr, axis=0)
std = np.nanstd(X_tr, axis=0) + 1e-6
X_tr_norm = np.nan_to_num((X_tr - mean) / std).astype(np.float32)
X_va_norm = np.nan_to_num((X_va - mean) / std).astype(np.float32)
X_te_norm = np.nan_to_num((X_te - mean) / std).astype(np.float32)

tr_loader = DataLoader(TensorDataset(torch.tensor(X_tr_norm), torch.tensor(y_tr, dtype=torch.float32)), batch_size=4096, shuffle=True)
va_loader = DataLoader(TensorDataset(torch.tensor(X_va_norm)), batch_size=8192, shuffle=False)
te_loader = DataLoader(TensorDataset(torch.tensor(X_te_norm)), batch_size=8192, shuffle=False)

pt_model = DeepResidualMatcher(len(FEATURES)).to(device)
opt = torch.optim.AdamW(pt_model.parameters(), lr=1e-3, weight_decay=1e-4)
crit = nn.BCEWithLogitsLoss()
scaler = torch.amp.GradScaler('cuda')

for epoch in range(1, 4):
    pt_model.train()
    for bx, by in tr_loader:
        bx, by = bx.to(device), by.to(device)
        opt.zero_grad()
        with torch.amp.autocast('cuda'):
            loss = crit(pt_model(bx), by)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

pt_model.eval()
def predict_pt(loader):
    preds = []
    with torch.no_grad():
        for (bx,) in loader:
            bx = bx.to(device)
            with torch.amp.autocast('cuda'):
                prob = torch.sigmoid(pt_model(bx))
            preds.extend(prob.cpu().numpy().tolist())
    return np.array(preds)

p_pt_va = predict_pt(va_loader)
p_pt_te = predict_pt(te_loader)

def compute_f05(eval_ids, gt, preds):
    f05s = []
    precs = []
    recs = []
    sing_cor = 0
    sing_tot = 0
    for s in eval_ids:
        t_set = gt.get(s, set())
        p_set = preds.get(s, set())
        if len(t_set) == 0:
            sing_tot += 1
            if len(p_set) == 0:
                sing_cor += 1
                f05s.append(1.0); precs.append(1.0); recs.append(1.0)
            else:
                f05s.append(0.0); precs.append(0.0); recs.append(1.0)
            continue
        if len(p_set) == 0:
            f05s.append(0.0); precs.append(0.0); recs.append(0.0)
            continue
        tp = len(t_set & p_set)
        p = tp / len(p_set)
        r = tp / len(t_set)
        precs.append(p); recs.append(r)
        d = 0.25 * p + r
        f05s.append((1.25 * p * r) / d if d > 0 else 0.0)
    return {
        "macro_f05": float(np.mean(f05s)),
        "macro_precision": float(np.mean(precs)),
        "macro_recall": float(np.mean(recs)),
        "singleton_accuracy": sing_cor / sing_tot if sing_tot > 0 else 1.0
    }

def eval_config(p_arr, base_t, margin_d, s_gate, eval_ids, gt, feat_df):
    df = feat_df.select(["source1_entity_id", "candidate_entity_id", "is_s2"]).with_columns(pl.Series("prob", p_arr))
    max_scores = df.group_by("source1_entity_id").agg(pl.col("prob").max().alias("max_prob"))
    s1_max = dict(zip(max_scores["source1_entity_id"], max_scores["max_prob"]))
    
    q = df.filter(pl.col("prob") >= base_t)
    s_max = q.group_by(["source1_entity_id", "is_s2"]).agg(pl.col("prob").max().alias("source_max_prob"))
    q = q.join(s_max, on=["source1_entity_id", "is_s2"], how="left").filter(pl.col("prob") >= (pl.col("source_max_prob") + margin_d))
    
    preds = {}
    for r in q.iter_rows(named=True):
        s1 = r["source1_entity_id"]
        if s1_max.get(s1, 0.0) >= s_gate:
            preds.setdefault(s1, set()).add(r["candidate_entity_id"])
    for s in eval_ids:
        if s not in preds: preds[s] = set()
    return compute_f05(eval_ids, gt, preds)

print("\n" + "="*70)
print("TESTING DIFFERENT BLEND WEIGHTS (LightGBM vs PyTorch GPU)")
print("="*70)
for w_lgb in [1.0, 0.85, 0.70, 0.50, 0.0]:
    w_pt = 1.0 - w_lgb
    p_v = w_lgb * p_lgb_va + w_pt * p_pt_va
    p_t = w_lgb * p_lgb_te + w_pt * p_pt_te
    
    # Fast grid search on val
    best_v_f05 = -1
    best_cfg = None
    for bt in [0.52, 0.55, 0.58]:
        for md in [-0.20, -0.25]:
            for sg in [0.60, 0.65]:
                res_v = eval_config(p_v, bt, md, sg, val_ids, gt_val, feat_val)
                if res_v["macro_f05"] > best_v_f05:
                    best_v_f05 = res_v["macro_f05"]
                    best_cfg = (bt, md, sg, res_v)
    
    bt, md, sg, res_v = best_cfg
    res_te = eval_config(p_t, bt, md, sg, test_ids, gt_test, feat_test)
    print(f"Weight LGB: {w_lgb:.2f} | PT: {w_pt:.2f}")
    print(f"  Val  F0.5: {res_v['macro_f05']*100:.2f}% (P: {res_v['macro_precision']*100:.2f}%, R: {res_v['macro_recall']*100:.2f}%, Sing: {res_v['singleton_accuracy']*100:.2f}%)")
    print(f"  Test F0.5: {res_te['macro_f05']*100:.2f}% (P: {res_te['macro_precision']*100:.2f}%, R: {res_te['macro_recall']*100:.2f}%, Sing: {res_te['singleton_accuracy']*100:.2f}%)")
    print(f"  Optimal cfg: base={bt}, margin={md}, gate={sg}\n")
