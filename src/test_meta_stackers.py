import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from scipy.special import logit, expit
import lightgbm as lgb

ROOT = Path(".")
train = pd.read_csv(ROOT / "data" / "train.csv")
y = (train["attrition"] == "Yes").astype(np.float64).values
folds = np.load(ROOT / "oof" / "folds_5skf.npy")

oof_files = sorted((ROOT / "oof").glob("*_oof.npy"))
oofs = {}
for f in oof_files:
    name = f.stem.replace("_oof", "")
    arr = np.load(f)
    if len(arr) == len(y) and not np.isnan(arr).any():
        oofs[name] = arr

names = list(oofs.keys())
eps = 1e-6
X_logit = np.column_stack([logit(np.clip(oofs[n], eps, 1 - eps)) for n in names])
print(f"Loaded {len(names)} OOFs.")

# 1. Tune LogisticRegression C in logit space
for C in [0.005, 0.01, 0.02, 0.05, 0.10, 0.25]:
    p = np.zeros(len(y))
    for f in range(5):
        tr, va = folds != f, folds == f
        m = LogisticRegression(C=C, max_iter=1000)
        m.fit(X_logit[tr], y[tr])
        p[va] = m.predict_proba(X_logit[va])[:, 1]
    print(f"LogReg Logit (C={C:<5}): {roc_auc_score(y, p):.6f}")

# 2. Ridge in logit space
for alpha in [100.0, 500.0, 2000.0, 10000.0]:
    p = np.zeros(len(y))
    for f in range(5):
        tr, va = folds != f, folds == f
        m = Ridge(alpha=alpha)
        m.fit(X_logit[tr], y[tr])
        p[va] = m.predict(X_logit[va])
    print(f"Ridge Logit (a={alpha:<7.0f}): {roc_auc_score(y, p):.6f}")

# 3. Non-negative / positive-only LogReg (prune weak/negative models > 0.8355)
good_idx = [i for i, n in enumerate(names) if roc_auc_score(y, oofs[n]) >= 0.8355]
X_good = X_logit[:, good_idx]
print(f"\nFiltered to {len(good_idx)} models >= 0.8355:")
for C in [0.01, 0.02, 0.05, 0.10]:
    p = np.zeros(len(y))
    for f in range(5):
        tr, va = folds != f, folds == f
        m = LogisticRegression(C=C, max_iter=1000)
        m.fit(X_good[tr], y[tr])
        p[va] = m.predict_proba(X_good[va])[:, 1]
    print(f"LogReg Good (C={C:<5}): {roc_auc_score(y, p):.6f}")

# 4. Shallow LightGBM Meta-Stacker on logit OOFs + row-wise stats
X_stats = np.column_stack([
    X_logit,
    X_good.mean(axis=1),
    X_good.std(axis=1),
    X_good.max(axis=1) - X_good.min(axis=1),
])
p_lgb = np.zeros(len(y))
for f in range(5):
    tr, va = folds != f, folds == f
    m = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.02, num_leaves=7, max_depth=3,
        min_child_samples=500, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=5.0, reg_lambda=20.0, random_state=42 + f, n_jobs=-1, verbose=-1
    )
    m.fit(X_stats[tr], y[tr], eval_set=[(X_stats[va], y[va])], callbacks=[lgb.early_stopping(40, verbose=False)])
    p_lgb[va] = m.predict_proba(X_stats[va])[:, 1]
print(f"Shallow LGBM Meta    : {roc_auc_score(y, p_lgb):.6f}")

# 5. Neural Net (MLP) Meta-Stacker on good logit OOFs
p_mlp = np.zeros(len(y))
for f in range(5):
    tr, va = folds != f, folds == f
    m = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=5.0, max_iter=50, early_stopping=True, random_state=42 + f)
    m.fit(X_good[tr], y[tr])
    p_mlp[va] = m.predict_proba(X_good[va])[:, 1]
print(f"MLP (32,16) Meta     : {roc_auc_score(y, p_mlp):.6f}")

# 6. Blend LogReg(C=0.02) + Shallow LGBM + MLP
p_lr = np.zeros(len(y))
for f in range(5):
    tr, va = folds != f, folds == f
    m = LogisticRegression(C=0.02, max_iter=1000)
    m.fit(X_logit[tr], y[tr])
    p_lr[va] = m.predict_proba(X_logit[va])[:, 1]

blend = 0.70 * logit(np.clip(p_lr, eps, 1 - eps)) + 0.15 * logit(np.clip(p_lgb, eps, 1 - eps)) + 0.15 * logit(np.clip(p_mlp, eps, 1 - eps))
print(f"Meta Blend (LR+LGB+MLP): {roc_auc_score(y, expit(blend)):.6f}")
