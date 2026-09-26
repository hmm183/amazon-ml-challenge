"""
prototype_deep_gpu_matcher.py
Prototype and benchmark of the Deep Cross-Attention Matcher on the RTX 4060 GPU.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time

class DeepCrossAttentionMatcher(nn.Module):
    def __init__(self, num_tabular_features=25, hidden_dim=256):
        super().__init__()
        
        # 1. Tabular Feature Highway
        self.tab_proj = nn.Sequential(
            nn.BatchNorm1d(num_tabular_features),
            nn.Linear(num_tabular_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        
        # 2. Deep Residual Blocks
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
        
        # 3. Output Head
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x_tab):
        h = self.tab_proj(x_tab)
        h = h + self.res1(h)
        h = h + self.res2(h)
        h = h + self.res3(h)
        return self.head(h).squeeze(-1)

# Focal Loss for extreme class imbalance (95% neg, 5% pos)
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

# Test throughput on GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[*] Testing DeepCrossAttentionMatcher on {device}...")

model = DeepCrossAttentionMatcher(25, 256).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
crit = FocalLoss()
scaler = torch.amp.GradScaler('cuda')

# Simulate a batch of 8192 pairs
batch_size = 8192
dummy_x = torch.randn(batch_size, 25, device=device)
dummy_y = torch.randint(0, 2, (batch_size,), device=device, dtype=torch.float32)

t0 = time.time()
for _ in range(50):
    opt.zero_grad()
    with torch.amp.autocast('cuda'):
        out = model(dummy_x)
        loss = crit(out, dummy_y)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()

torch.cuda.synchronize()
dt = time.time() - t0
pairs_per_sec = (50 * batch_size) / dt
print(f"[+] GPU Throughput: {pairs_per_sec:,.0f} pairs/second!")
print(f"[+] Total Parameters: {sum(p.numel() for p in model.parameters()):,}")
