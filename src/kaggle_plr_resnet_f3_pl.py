# ============================================================
# Kaggle GPU Notebook: PyTorch PLR-ResNet on F3 + Soft Pseudo-Labels (v28_catpl)
# ============================================================
# Run in Kaggle Notebook with Accelerator = GPU (T4 or P100)
# Upload `final_submission_v28_catpl.csv` to Kaggle (e.g. via "+ Upload" -> Dataset)
# and attach both `playground-series-s6e12` and your teacher submission dataset.

import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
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

# Auto-locate teacher submission CSV anywhere in /kaggle/input or working dir
teacher_candidates = list(Path("/kaggle/input").rglob("final_submission*.csv")) + list(Path(".").glob("final_submission*.csv"))
assert len(teacher_candidates) > 0, "Attach final_submission_v28_catpl.csv (or final_submission.csv) in /kaggle/input!"
TEACHER_PATH = teacher_candidates[0]
print(f"[STEP 1/3] Using teacher PL file: {TEACHER_PATH}", flush=True)

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
sub_teacher = pd.read_csv(TEACHER_PATH)
p_test_pl = sub_teacher["attrition"].values.astype(np.float32)

y = (train["attrition"] == "Yes").astype(np.float32).values
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = np.zeros(len(train), dtype=np.int64)
for f, (_, va) in enumerate(skf.split(train, y.astype(int))):
    folds[va] = f

num_cols = [c for c in train.select_dtypes(include=[np.number]).columns if c != "id"]
cat_cols = [c for c in train.select_dtypes(exclude=[np.number]).columns if c != "attrition"]
float_cols = [c for c in num_cols if train[c].dtype == float]

X_base = train.drop(columns=["id", "attrition"]).copy()
X_test_base = test.drop(columns=["id"]).copy()

for c in float_cols:
    X_base[f"{c}_floor"] = np.floor(train[c].values).astype(int)
    X_test_base[f"{c}_floor"] = np.floor(test[c].values).astype(int)

exact_int_cols = ["monthly_income", "commute_minutes", "age", "training_hours", "business_travel_days_per_year"]
for c in exact_int_cols:
    vc = pd.concat([train[c], test[c]]).value_counts()
    X_base[f"{c}_freq"] = np.log1p(train[c].map(vc).values).astype(np.float32)
    X_test_base[f"{c}_freq"] = np.log1p(test[c].map(vc).values).astype(np.float32)

pairs_2way = [
    ("burnout_score_floor", "engagement_score_floor"),
    ("burnout_score_floor", "work_mode"),
    ("engagement_score_floor", "work_mode"),
    ("engagement_score_floor", "manager_support_score_floor"),
    ("burnout_score_floor", "work_life_balance_score_floor"),
    ("work_life_balance_score_floor", "overtime_hours_per_week_floor"),
    ("salary_hike_pct_floor", "years_since_promotion_floor"),
    ("work_mode", "commute_minutes"),
    ("work_mode", "overtime_hours_per_week_floor"),
    ("job_role", "work_mode"),
]
triples_3way = [
    ("burnout_score_floor", "engagement_score_floor", "work_mode"),
    ("burnout_score_floor", "work_life_balance_score_floor", "work_mode"),
    ("engagement_score_floor", "manager_support_score_floor", "work_mode"),
    ("burnout_score_floor", "overtime_hours_per_week_floor", "work_mode"),
]

group_specs = []
for c in exact_int_cols:
    group_specs.append((f"{c}_te", train[c].values, test[c].values, 15.0))
for c1, c2 in pairs_2way:
    k_tr = (X_base[c1].astype(str) + "_" + X_base[c2].astype(str)).values
    k_te = (X_test_base[c1].astype(str) + "_" + X_test_base[c2].astype(str)).values
    group_specs.append((f"te2_{c1}_{c2}", k_tr, k_te, 20.0))
for c1, c2, c3 in triples_3way:
    k_tr = (X_base[c1].astype(str) + "_" + X_base[c2].astype(str) + "_" + X_base[c3].astype(str)).values
    k_te = (X_test_base[c1].astype(str) + "_" + X_test_base[c2].astype(str) + "_" + X_test_base[c3].astype(str)).values
    group_specs.append((f"te3_{c1}_{c2}_{c3}", k_tr, k_te, 30.0))

all_cat_cols = cat_cols + [f"{c}_floor" for c in float_cols]
cat_cardinalities = []
for c in all_cat_cols:
    combined = pd.concat([X_base[c].astype(str), X_test_base[c].astype(str)])
    cats = sorted(combined.unique())
    mapping = {v: i for i, v in enumerate(cats)}
    X_base[c] = X_base[c].astype(str).map(mapping).astype(np.int64)
    X_test_base[c] = X_test_base[c].astype(str).map(mapping).astype(np.int64)
    cat_cardinalities.append(len(cats))

te_cols = [s[0] for s in group_specs]
num_feat_cols = [c for c in X_base.columns if c not in all_cat_cols] + te_cols


class PeriodicEmbedding(nn.Module):
    """Learnable Fourier/Periodic encoding for continuous features (Gorishniy et al.)."""
    def __init__(self, n_features: int, n_bins: int = 16, sigma: float = 0.1):
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(n_features, n_bins) * sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F) -> (B, F, n_bins) -> sin/cos -> (B, F * 2 * n_bins)
        v = 2.0 * np.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
        return torch.cat([torch.sin(v), torch.cos(v)], dim=-1).flatten(1)


class PLRResNet(nn.Module):
    def __init__(self, n_num: int, cardinalities: list[int], d_model: int = 256, n_blocks: int = 3, dropout: float = 0.2):
        super().__init__()
        self.plr = PeriodicEmbedding(n_num, n_bins=16, sigma=0.1)
        self.num_proj = nn.Linear(n_num * 32, n_num * 8)
        self.embs = nn.ModuleList([
            nn.Embedding(card, min(16, max(4, (card + 1) // 2))) for card in cardinalities
        ])
        in_dim = n_num + n_num * 8 + sum(e.embedding_dim for e in self.embs)
        self.input_layer = nn.Sequential(nn.Linear(in_dim, d_model), nn.BatchNorm1d(d_model), nn.SiLU())
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.BatchNorm1d(d_model),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
                nn.BatchNorm1d(d_model),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            for _ in range(n_blocks)
        ])
        self.head = nn.Sequential(nn.BatchNorm1d(d_model), nn.SiLU(), nn.Linear(d_model, 1))

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        plr_out = torch.relu(self.num_proj(self.plr(x_num)))
        cat_out = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        h = self.input_layer(torch.cat([x_num, plr_out] + cat_out, dim=1))
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h).squeeze(-1)


oof_preds = np.zeros(len(train), dtype=np.float64)
test_preds = np.zeros(len(test), dtype=np.float64)

print("[STEP 2/3] Training 5-fold PLR-ResNet with Soft-PL (w=0.50)...", flush=True)
for fold in range(5):
    ft = time.time()
    torch.manual_seed(42 + fold)
    np.random.seed(42 + fold)

    tr_idx = folds != fold
    va_idx = folds == fold
    other_folds = [f for f in range(5) if f != fold]
    gmean = float(y[tr_idx].mean())

    X_tr = X_base.iloc[tr_idx].copy()
    X_va = X_base.iloc[va_idx].copy()
    X_te = X_test_base.copy()

    tr_folds = folds[tr_idx]
    y_tr = y[tr_idx]
    for col_name, k_all, k_test, smooth in group_specs:
        tr_te = np.zeros(tr_idx.sum(), dtype=np.float32)
        k_tr_all = k_all[tr_idx]
        for inf in other_folds:
            itr = tr_folds != inf
            iva = tr_folds == inf
            m_inf = float(y_tr[itr].mean())
            s = pd.DataFrame({"k": k_tr_all[itr], "y": y_tr[itr]}).groupby("k")["y"].agg(["count", "sum"])
            mp = (s["sum"] + smooth * m_inf) / (s["count"] + smooth)
            tr_te[iva] = pd.Series(k_tr_all[iva]).map(mp).fillna(m_inf).values
        s_full = pd.DataFrame({"k": k_tr_all, "y": y_tr}).groupby("k")["y"].agg(["count", "sum"])
        mp_full = (s_full["sum"] + smooth * gmean) / (s_full["count"] + smooth)
        X_tr[col_name] = tr_te
        X_va[col_name] = pd.Series(k_all[va_idx]).map(mp_full).fillna(gmean).values.astype(np.float32)
        X_te[col_name] = pd.Series(k_test).map(mp_full).fillna(gmean).values.astype(np.float32)

    scaler = StandardScaler()
    X_tr_num = scaler.fit_transform(X_tr[num_feat_cols].values.astype(np.float32))
    X_va_num = scaler.transform(X_va[num_feat_cols].values.astype(np.float32))
    X_te_num = scaler.transform(X_te[num_feat_cols].values.astype(np.float32))

    X_tr_cat = X_tr[all_cat_cols].values
    X_va_cat = X_va[all_cat_cols].values
    X_te_cat = X_te[all_cat_cols].values

    # Combine train fold (w=1.0) + test Soft-PL (w=0.50)
    X_comb_num = np.vstack([X_tr_num, X_te_num])
    X_comb_cat = np.vstack([X_tr_cat, X_te_cat])
    y_comb = np.concatenate([y_tr, p_test_pl])
    w_comb = np.concatenate([np.ones(len(y_tr), dtype=np.float32), np.full(len(p_test_pl), 0.50, dtype=np.float32)])

    tr_ds = TensorDataset(
        torch.tensor(X_comb_num), torch.tensor(X_comb_cat),
        torch.tensor(y_comb), torch.tensor(w_comb)
    )
    tr_loader = DataLoader(tr_ds, batch_size=2048, shuffle=True, drop_last=False)

    model = PLRResNet(len(num_feat_cols), cat_cardinalities, d_model=256, n_blocks=3, dropout=0.20).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 20
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    best_auc = 0.0
    best_va_preds = None
    best_state = None

    va_num_t = torch.tensor(X_va_num, device=device)
    va_cat_t = torch.tensor(X_va_cat, device=device)
    y_va_np = y[va_idx]

    for ep in range(epochs):
        model.train()
        for bx_num, bx_cat, by, bw in tr_loader:
            bx_num, bx_cat, by, bw = bx_num.to(device), bx_cat.to(device), by.to(device), bw.to(device)
            opt.zero_grad()
            logits = model(bx_num, bx_cat)
            loss = (loss_fn(logits, by) * bw).mean()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_preds = []
            for i in range(0, len(va_num_t), 8192):
                va_preds.append(torch.sigmoid(model(va_num_t[i:i+8192], va_cat_t[i:i+8192])).cpu().numpy())
            va_preds = np.concatenate(va_preds)
            auc = roc_auc_score(y_va_np, va_preds)
            if auc > best_auc:
                best_auc = auc
                best_va_preds = va_preds
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    oof_preds[va_idx] = best_va_preds
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    te_num_t = torch.tensor(X_te_num, device=device)
    te_cat_t = torch.tensor(X_te_cat, device=device)
    with torch.no_grad():
        te_preds = []
        for i in range(0, len(te_num_t), 8192):
            te_preds.append(torch.sigmoid(model(te_num_t[i:i+8192], te_cat_t[i:i+8192])).cpu().numpy())
        test_preds += np.concatenate(te_preds) / 5.0

    print(f"  -> [PLR-ResNet F3 PL] Fold {fold+1}/5 DONE | Best AUC={best_auc:.6f} | {time.time()-ft:.1f}s", flush=True)

full_auc = roc_auc_score(y, oof_preds)
print(f"\n[STEP 3/3 DONE] PLR-ResNet F3 + Soft-PL 5-Fold OOF AUC={full_auc:.6f} | Total: {time.time()-t_start:.1f}s", flush=True)
np.save("plr_resnet_f3_pl_oof.npy", oof_preds)
np.save("plr_resnet_f3_pl_test.npy", test_preds)
pd.DataFrame({"id": test["id"], "attrition": test_preds}).to_csv("sub_plr_resnet_f3_pl.csv", index=False)
