import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import QuantileTransformer, OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score
from utils import load_raw, get_folds

torch.set_num_threads(12)
t0 = time.time()
train, test, y = load_raw()
folds = get_folds(y)
tr_idx = folds != 0
va_idx = folds == 0

feat_cols = [c for c in test.columns if c != "id"]
cat_cols = [c for c in feat_cols if train[c].dtype == "object" or str(train[c].dtype) == "str"]
num_cols = [c for c in feat_cols if c not in cat_cols and c != "uses_ai_tools_at_work"]

# 1. Test LightGBM linear_tree=True
X_lgb = train[feat_cols].copy()
for c in cat_cols:
    cats = sorted(X_lgb[c].astype(str).unique())
    X_lgb[c] = X_lgb[c].astype(str).map({v: i for i, v in enumerate(cats)}).astype(np.int32)
X_lgb["uses_ai_tools_at_work"] = X_lgb["uses_ai_tools_at_work"].astype(np.int8)

for nl in [4, 8]:
    m = lgb.LGBMClassifier(
        objective="binary", metric="auc", n_estimators=4000,
        learning_rate=0.04, num_leaves=nl, linear_tree=True,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        min_child_samples=500, reg_alpha=2.0, reg_lambda=30.0, linear_lambda=10.0,
        n_jobs=-1, random_state=42, verbose=-1
    )
    m.fit(
        X_lgb.iloc[tr_idx], y[tr_idx],
        eval_set=[(X_lgb.iloc[va_idx], y[va_idx])],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(150, verbose=False)],
    )
    p = m.predict_proba(X_lgb.iloc[va_idx])[:, 1]
    print(f"LGB linear_tree=True (leaves={nl:2d}) | iter={m.best_iteration_:4d} | Fold0 AUC={roc_auc_score(y[va_idx], p):.6f} | {time.time()-t0:.1f}s", flush=True)

# 2. Test Clean PyTorch MLP with QuantileTransformer + OneHotEncoder
qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=42)
X_num_tr = qt.fit_transform(train.loc[tr_idx, num_cols].values).astype(np.float32)
X_num_va = qt.transform(train.loc[va_idx, num_cols].values).astype(np.float32)

ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
X_cat_tr = ohe.fit_transform(train.loc[tr_idx, cat_cols].astype(str)).astype(np.float32)
X_cat_va = ohe.transform(train.loc[va_idx, cat_cols].astype(str)).astype(np.float32)

ai_tr = train.loc[tr_idx, "uses_ai_tools_at_work"].astype(np.float32).values[:, None]
ai_va = train.loc[va_idx, "uses_ai_tools_at_work"].astype(np.float32).values[:, None]

X_mlp_tr = np.hstack([X_num_tr, ai_tr, X_cat_tr])
X_mlp_va = np.hstack([X_num_va, ai_va, X_cat_va])

class CleanMLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

torch.manual_seed(42)
tr_ds = TensorDataset(torch.from_numpy(X_mlp_tr), torch.from_numpy(y[tr_idx].astype(np.float32)))
va_ds = TensorDataset(torch.from_numpy(X_mlp_va))
tr_loader = DataLoader(tr_ds, batch_size=2048, shuffle=True)
va_loader = DataLoader(va_ds, batch_size=4096, shuffle=False)

mlp = CleanMLP(X_mlp_tr.shape[1])
opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-5)
loss_fn = nn.BCEWithLogitsLoss()

best_auc = 0.0
for ep in range(20):
    mlp.train()
    for bx, by in tr_loader:
        opt.zero_grad()
        loss = loss_fn(mlp(bx), by)
        loss.backward()
        opt.step()
    sched.step()
    mlp.eval()
    preds = []
    with torch.no_grad():
        for (bx,) in va_loader:
            preds.append(torch.sigmoid(mlp(bx)).numpy())
    auc = roc_auc_score(y[va_idx], np.concatenate(preds))
    best_auc = max(best_auc, auc)
    if (ep + 1) % 5 == 0 or auc == best_auc:
        print(f"CleanMLP ep={ep+1:2d} | Fold0 AUC={auc:.6f} (best={best_auc:.6f}) | {time.time()-t0:.1f}s", flush=True)
