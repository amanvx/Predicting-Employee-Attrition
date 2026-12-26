import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.special import logit, expit
from scipy.stats import rankdata

t0 = time.time()
ROOT = Path(".")
train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
y = (train["attrition"] == "Yes").astype(np.float64).values
folds = np.load(ROOT / "oof" / "folds_5skf.npy")

oof_files = sorted((ROOT / "oof").glob("*_oof.npy"))
oofs, tests = {}, {}
for f in oof_files:
    name = f.stem.replace("_oof", "")
    tf = ROOT / "oof" / f"{name}_test.npy"
    if not tf.exists():
        continue
    arr = np.load(f)
    tarr = np.load(tf)
    if len(arr) == len(y) and not np.isnan(arr).any() and not np.isnan(tarr).any():
        oofs[name] = arr
        tests[name] = tarr

drop_pl = {"lgb_linear_f3_pl", "lgb_linear_f3_l8_pl", "lgb_linear_f3_l3_pl"}
keep_names = [n for n in oofs if n not in drop_pl]
print(f"v31 Pool: {len(keep_names)} models")

eps = 1e-6
X_oof = np.column_stack([logit(np.clip(oofs[n], eps, 1 - eps)) for n in keep_names])
X_test = np.column_stack([logit(np.clip(tests[n], eps, 1 - eps)) for n in keep_names])

# 1. Logit-Space Linear Metastack (C=0.01 & C=0.02)
lr_oofs, lr_tests = {}, {}
for C in [0.01, 0.02]:
    mo = np.zeros(len(y))
    mt = np.zeros(len(test))
    coefs = np.zeros(len(keep_names))
    for fold in range(5):
        tr, va = folds != fold, folds == fold
        lr = LogisticRegression(C=C, max_iter=1000).fit(X_oof[tr], y[tr])
        mo[va] = lr.predict_proba(X_oof[va])[:, 1]
        mt += lr.predict_proba(X_test)[:, 1] / 5.0
        coefs += lr.coef_[0] / 5.0
    lr_oofs[C], lr_tests[C] = mo, mt
    print(f"[LogReg C={C:<4}] 5-Fold OOF AUC: {roc_auc_score(y, mo):.6f}")
    if C == 0.01:
        for hn in ["hierboost_xgb3", "hierboost_cat4", "hierglm_parzen", "tabm_f3", "plr_resnet_f3_pl"]:
            if hn in keep_names:
                print(f"  weight {hn:20s}: {coefs[keep_names.index(hn)]:+.4f}")

# 2. 2nd-Level TabResNet Metastack on Top Orthogonal Family OOFs (Logit + Rank)
# Select top diverse representatives + LogReg OOF anchor to avoid collinearity
ortho_names = [
    "hierboost_xgb3", "hierboost_cat4", "hierglm_parzen",
    "xgb_f3_pl_gpu", "xgb_f3_d4_pl_gpu", "lgb_linear_f3_l5_pl", "lgb_f3_l4_pl",
    "lgb_linear_f3_orig_pl", "cat_f3_pl_gpu", "tabm_f3", "realmlp_f3",
    "plr_resnet_f3_pl", "cat_stair_d2", "tabm_stair", "staircase_lr", "baseline_spline_lr"
]
ortho_names = [n for n in ortho_names if n in oofs]
print(f"\n[TabResNet Metastack] Training on {len(ortho_names)} orthogonal families (logit + rank)...")

X_meta_oof = np.hstack([
    np.column_stack([logit(np.clip(oofs[n], eps, 1 - eps)) for n in ortho_names]),
    np.column_stack([rankdata(oofs[n]) / len(y) - 0.5 for n in ortho_names]),
]).astype(np.float32)
X_meta_test = np.hstack([
    np.column_stack([logit(np.clip(tests[n], eps, 1 - eps)) for n in ortho_names]),
    np.column_stack([rankdata(tests[n]) / len(test) - 0.5 for n in ortho_names]),
]).astype(np.float32)


class TabResNetMeta(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, dropout: float = 0.25):
        super().__init__()
        self.skip = nn.Linear(in_dim, 1)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.block = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + self.block(h)
        return (self.skip(x) + 0.3 * self.head(h)).squeeze(-1)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
res_oof = np.zeros(len(y), dtype=np.float64)
res_test = np.zeros(len(test), dtype=np.float64)

for fold in range(5):
    torch.manual_seed(42 + fold)
    tr, va = folds != fold, folds == fold
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_meta_oof[tr])
    X_va = sc.transform(X_meta_oof[va])
    X_te = sc.transform(X_meta_test)

    tr_x_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    tr_y_t = torch.tensor(y[tr], dtype=torch.float32, device=device)
    va_t = torch.tensor(X_va, dtype=torch.float32, device=device)
    model = TabResNetMeta(X_tr.shape[1], hidden=64, dropout=0.30).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-5)
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc, best_va, best_state = 0.0, None, None
    n_tr = len(X_tr)
    bs = 16384
    for ep in range(20):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, bs):
            idx = perm[i:i+bs]
            opt.zero_grad()
            loss = loss_fn(model(tr_x_t[idx]), tr_y_t[idx])
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(model(va_t)).cpu().numpy()
            auc = roc_auc_score(y[va], p_va)
            if auc > best_auc:
                best_auc, best_va = auc, p_va
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
    print(f"  TabResNet Fold {fold} best AUC: {best_auc:.6f}", flush=True)
    res_oof[va] = best_va
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        res_test += torch.sigmoid(model(torch.tensor(X_te, dtype=torch.float32, device=device))).cpu().numpy() / 5.0

res_auc = roc_auc_score(y, res_oof)
print(f"[TabResNet Metastack] 5-Fold OOF AUC: {res_auc:.6f}")

# Blend LogReg(C=0.01) + TabResNet Metastack in logit space
for w_res in [0.0, 0.25, 0.50, 0.75, 1.0]:
    b_oof = expit((1 - w_res) * logit(np.clip(lr_oofs[0.01], eps, 1 - eps)) + w_res * logit(np.clip(res_oof, eps, 1 - eps)))
    print(f"  Blend (w_tabresnet={w_res:.2f}): OOF AUC = {roc_auc_score(y, b_oof):.6f}")

best_blend_oof = expit(0.75 * logit(np.clip(lr_oofs[0.01], eps, 1 - eps)) + 0.25 * logit(np.clip(res_oof, eps, 1 - eps)))
best_blend_test = expit(0.75 * logit(np.clip(lr_tests[0.01], eps, 1 - eps)) + 0.25 * logit(np.clip(res_test, eps, 1 - eps)))
print(f"\nFinal v31 (75% LogReg + 25% TabResNet) OOF AUC: {roc_auc_score(y, best_blend_oof):.6f} | elapsed={time.time()-t0:.1f}s")

sub_path = ROOT / "submissions" / "final_submission_v31_hierboost.csv"
pd.DataFrame({"id": test["id"].values, "attrition": np.clip(best_blend_test, 0.0, 1.0)}).to_csv(sub_path, index=False)
pd.DataFrame({"id": test["id"].values, "attrition": np.clip(best_blend_test, 0.0, 1.0)}).to_csv(ROOT / "submissions" / "final_submission.csv", index=False)
print(f"Saved -> {sub_path}")
