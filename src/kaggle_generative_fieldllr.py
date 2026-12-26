# ============================================================
# Kaggle GPU Notebook: Causal Generative Field-LLR Transformer (GenTF-style)
# ============================================================
# Run in Kaggle Notebook with Accelerator = GPU (T4 or P100)
# Pure from-scratch generative density model: learns P(x_i | x_<i, y)
# across 6 column orderings and extracts per-field Log-Likelihood Ratios (Field-LLRs).
# Outputs: gen_causal_fieldllr_oof.npy, gen_causal_fieldllr_test.npy, sub_gen_fieldllr.csv

import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

t_start = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[STEP 1/3] Device: {device}", flush=True)

candidates = [
    Path("/kaggle/input/competitions/playground-series-s6e12"),
    Path("/kaggle/input/playground-series-s6e12"),
]
DATA_DIR = next((p for p in candidates if (p / "train.csv").exists()), None)
assert DATA_DIR is not None, "Attach playground-series-s6e12 competition data!"

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
y = (train["attrition"] == "Yes").astype(np.int64).values

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = np.zeros(len(train), dtype=np.int64)
for f, (_, va) in enumerate(skf.split(train, y)):
    folds[va] = f

feat_cols = [c for c in train.columns if c not in ["id", "attrition"]]
num_cols = [c for c in train.select_dtypes(include=[np.number]).columns if c != "id"]
cat_cols = [c for c in train.select_dtypes(exclude=[np.number]).columns if c != "attrition"]
n_fields = len(feat_cols)

# Pre-encode categoricals to integers
X_raw_tr = train[feat_cols].copy()
X_raw_te = test[feat_cols].copy()
cat_cards = {}
for c in cat_cols:
    cats = sorted(pd.concat([X_raw_tr[c], X_raw_te[c]]).astype(str).unique())
    mp = {v: i for i, v in enumerate(cats)}
    X_raw_tr[c] = X_raw_tr[c].astype(str).map(mp).astype(np.int64)
    X_raw_te[c] = X_raw_te[c].astype(str).map(mp).astype(np.int64)
    cat_cards[c] = len(cats)

# Define 6 diverse column orderings
rng = np.random.default_rng(42)
orderings = [
    np.arange(n_fields),                          # csv
    np.arange(n_fields)[::-1].copy(),             # rev_csv
    rng.permutation(n_fields),                    # perm1
    rng.permutation(n_fields),                    # perm2
    rng.permutation(n_fields),                    # perm3
    rng.permutation(n_fields),                    # perm4
]


class CausalFieldTransformer(nn.Module):
    """Autoregressive generative transformer conditioned on class token y in {0, 1}."""
    def __init__(self, field_cards: list[int], d_model: int = 128, n_heads: int = 4, n_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.n_fields = len(field_cards)
        self.y_emb = nn.Embedding(2, d_model)
        self.field_embs = nn.ModuleList([nn.Embedding(c, d_model) for c in field_cards])
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_fields + 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.heads = nn.ModuleList([nn.Linear(d_model, c) for c in field_cards])

    def forward(self, x_tokens: torch.Tensor, y_cond: torch.Tensor) -> list[torch.Tensor]:
        # x_tokens: (B, F) in the ordering; y_cond: (B,)
        B, F_len = x_tokens.shape
        tok_embs = [self.y_emb(y_cond).unsqueeze(1)]
        for i in range(F_len - 1):
            tok_embs.append(self.field_embs[i](x_tokens[:, i]).unsqueeze(1))
        h = torch.cat(tok_embs, dim=1) + self.pos_emb[:, :F_len, :]
        mask = torch.triu(torch.ones(F_len, F_len, device=x_tokens.device, dtype=torch.bool), diagonal=1)
        h = self.norm(self.transformer(h, mask=mask))
        # Position i predicts field i
        return [self.heads[i](h[:, i, :]) for i in range(F_len)]


def compute_field_llrs(model, x_np: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    N, F_len = x_np.shape
    llrs = np.zeros((N, F_len), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, N, batch_size):
            xb = torch.tensor(x_np[i:i+batch_size], device=device, dtype=torch.long)
            y1 = torch.ones(len(xb), device=device, dtype=torch.long)
            y0 = torch.zeros(len(xb), device=device, dtype=torch.long)
            logits1 = model(xb, y1)
            logits0 = model(xb, y0)
            for j in range(F_len):
                lp1 = F.log_softmax(logits1[j], dim=-1).gather(1, xb[:, j:j+1]).squeeze(1)
                lp0 = F.log_softmax(logits0[j], dim=-1).gather(1, xb[:, j:j+1]).squeeze(1)
                llrs[i:i+batch_size, j] = (lp1 - lp0).cpu().numpy()
    return llrs


oof_preds = np.zeros(len(train), dtype=np.float64)
test_preds = np.zeros(len(test), dtype=np.float64)
n_bins = 32

print("[STEP 2/3] Training 5-fold 6-Order Causal Field-LLR Generative Transformer...", flush=True)
for fold in range(5):
    ft = time.time()
    torch.manual_seed(42 + fold)
    np.random.seed(42 + fold)

    tr_idx = folds != fold
    va_idx = folds == fold

    # Quantile-bin numeric features strictly inside fold
    kbd = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile", subsample=200_000)
    num_tr_binned = kbd.fit_transform(X_raw_tr.iloc[tr_idx][num_cols].values).astype(np.int64)
    num_va_binned = kbd.transform(X_raw_tr.iloc[va_idx][num_cols].values).astype(np.int64)
    num_te_binned = kbd.transform(X_raw_te[num_cols].values).astype(np.int64)

    X_tok_tr = np.zeros((tr_idx.sum(), n_fields), dtype=np.int64)
    X_tok_va = np.zeros((va_idx.sum(), n_fields), dtype=np.int64)
    X_tok_te = np.zeros((len(test), n_fields), dtype=np.int64)
    base_cards = []
    num_map = {c: idx for idx, c in enumerate(num_cols)}
    for j, c in enumerate(feat_cols):
        if c in num_map:
            idx = num_map[c]
            X_tok_tr[:, j] = np.clip(num_tr_binned[:, idx], 0, n_bins - 1)
            X_tok_va[:, j] = np.clip(num_va_binned[:, idx], 0, n_bins - 1)
            X_tok_te[:, j] = np.clip(num_te_binned[:, idx], 0, n_bins - 1)
            base_cards.append(n_bins)
        else:
            X_tok_tr[:, j] = X_raw_tr.iloc[tr_idx][c].values
            X_tok_va[:, j] = X_raw_tr.iloc[va_idx][c].values
            X_tok_te[:, j] = X_raw_te[c].values
            base_cards.append(cat_cards[c])

    # Accumulate Field-LLRs in canonical field order across all 6 permutations
    llr_tr_acc = np.zeros((tr_idx.sum(), n_fields), dtype=np.float32)
    llr_va_acc = np.zeros((va_idx.sum(), n_fields), dtype=np.float32)
    llr_te_acc = np.zeros((len(test), n_fields), dtype=np.float32)

    y_tr_np = y[tr_idx]
    for ord_idx, perm in enumerate(orderings):
        perm_cards = [base_cards[p] for p in perm]
        ds_tr = TensorDataset(torch.tensor(X_tok_tr[:, perm], dtype=torch.long), torch.tensor(y_tr_np, dtype=torch.long))
        dl_tr = DataLoader(ds_tr, batch_size=2048, shuffle=True, drop_last=False)

        model = CausalFieldTransformer(perm_cards, d_model=128, n_heads=4, n_layers=3, dropout=0.1).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
        epochs = 12
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

        for ep in range(epochs):
            model.train()
            for bx, by in dl_tr:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad()
                logits_list = model(bx, by)
                loss = sum(F.cross_entropy(logits_list[j], bx[:, j]) for j in range(n_fields)) / n_fields
                loss.backward()
                opt.step()
            sched.step()

        inv_perm = np.argsort(perm)
        llr_tr_acc += compute_field_llrs(model, X_tok_tr[:, perm])[:, inv_perm] / len(orderings)
        llr_va_acc += compute_field_llrs(model, X_tok_va[:, perm])[:, inv_perm] / len(orderings)
        llr_te_acc += compute_field_llrs(model, X_tok_te[:, perm])[:, inv_perm] / len(orderings)

    # Fit regularized LogReg on the 27 averaged Field-LLRs
    sc = StandardScaler()
    L_tr = sc.fit_transform(llr_tr_acc)
    L_va = sc.transform(llr_va_acc)
    L_te = sc.transform(llr_te_acc)
    clf = LogisticRegression(C=0.05, max_iter=500).fit(L_tr, y_tr_np)
    p_va = clf.predict_proba(L_va)[:, 1]
    oof_preds[va_idx] = p_va
    test_preds += clf.predict_proba(L_te)[:, 1] / 5.0
    print(f"  -> [GenTF Field-LLR] Fold {fold+1}/5 DONE | AUC={roc_auc_score(y[va_idx], p_va):.6f} | {time.time()-ft:.1f}s", flush=True)

full_auc = roc_auc_score(y, oof_preds)
print(f"\n[STEP 3/3 DONE] GenTF 6-Order Field-LLR 5-Fold OOF AUC={full_auc:.6f} | Total: {time.time()-t_start:.1f}s", flush=True)
np.save("gen_causal_fieldllr_oof.npy", oof_preds)
np.save("gen_causal_fieldllr_test.npy", test_preds)
pd.DataFrame({"id": test["id"], "attrition": test_preds}).to_csv("sub_gen_fieldllr.csv", index=False)
