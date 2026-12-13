import os
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from scipy.special import logit, expit
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from utils import load_raw, get_folds, SUB_DIR, OOF_DIR

t0 = time.time()
train, test, y = load_raw()
folds = get_folds(y)

model_names = [
    "xgb_optuna_gpu", "xgb_optuna_orig", "xgb_d3", "xgb_d3_v2", "xgb_d2",
    "lgb_linear_l4_v2", "lgb_linear_l4", "lgb_linear_l5",
    "lgb_l3_v3", "lgb_l3_v2", "lgb_l3",
    "cat_gpu_d2", "cat_gpu_d3", "cat_d2",
    "tabm_kaggle", "realmlp_kaggle", "hgb_l5", "baseline_spline_lr"
]

eps = 1e-6
oof_logits = np.column_stack([logit(np.clip(np.load(os.path.join(OOF_DIR, f"{m}_oof.npy")), eps, 1 - eps)) for m in model_names])
test_logits = np.column_stack([logit(np.clip(np.load(os.path.join(OOF_DIR, f"{m}_test.npy")), eps, 1 - eps)) for m in model_names])

# Baseline: Logit-LR on selected 18 models
lr_oof = np.zeros(len(y))
lr_test = np.zeros(len(test))
for fold in range(5):
    tr_idx, va_idx = folds != fold, folds == fold
    lr = LogisticRegression(C=0.05, max_iter=1000)
    lr.fit(oof_logits[tr_idx], y[tr_idx])
    lr_oof[va_idx] = lr.predict_proba(oof_logits[va_idx])[:, 1]
    lr_test += lr.predict_proba(test_logits)[:, 1] / 5.0
print(f"1. Logit-LR (18 selected) OOF AUC     : {roc_auc_score(y, lr_oof):.6f}", flush=True)

# 2. Add key regime features for context-aware L2 stacking
ctx_cols = ["work_mode", "burnout_score", "engagement_score", "overtime_hours_per_week", "manager_support_score", "work_life_balance_score"]
X_ctx_tr = train[ctx_cols].copy()
X_ctx_te = test[ctx_cols].copy()
wm_map = {"Remote": 0, "Hybrid": 1, "Onsite": 2}
X_ctx_tr["work_mode"] = X_ctx_tr["work_mode"].astype(str).map(wm_map).astype(np.float32)
X_ctx_te["work_mode"] = X_ctx_te["work_mode"].astype(str).map(wm_map).astype(np.float32)

# Also add OOF logit mean & std across models
oof_mean = oof_logits.mean(axis=1, keepdims=True)
oof_std = oof_logits.std(axis=1, keepdims=True)
te_mean = test_logits.mean(axis=1, keepdims=True)
te_std = test_logits.std(axis=1, keepdims=True)

X_l2_tr = np.hstack([oof_logits, oof_mean, oof_std, X_ctx_tr.values.astype(np.float32)])
X_l2_te = np.hstack([test_logits, te_mean, te_std, X_ctx_te.values.astype(np.float32)])

# 2a. L2 XGBoost (depth=2, strong reg)
xgb_l2_oof = np.zeros(len(y))
xgb_l2_test = np.zeros(len(test))
for fold in range(5):
    tr_idx, va_idx = folds != fold, folds == fold
    m = xgb.XGBClassifier(
        n_estimators=1500, learning_rate=0.02, max_depth=2,
        min_child_weight=500, subsample=0.8, colsample_bytree=0.6,
        reg_alpha=10.0, reg_lambda=50.0, eval_metric="auc",
        tree_method="hist", device="cuda", early_stopping_rounds=100, random_state=42 + fold
    )
    m.fit(X_l2_tr[tr_idx], y[tr_idx], eval_set=[(X_l2_tr[va_idx], y[va_idx])], verbose=False)
    xgb_l2_oof[va_idx] = m.predict_proba(X_l2_tr[va_idx])[:, 1]
    xgb_l2_test += m.predict_proba(X_l2_te)[:, 1] / 5.0
print(f"2. Context-Aware L2 XGB (d=2) OOF AUC : {roc_auc_score(y, xgb_l2_oof):.6f}", flush=True)

# 2b. L2 LightGBM linear_tree=True (leaves=3)
lgb_l2_oof = np.zeros(len(y))
lgb_l2_test = np.zeros(len(test))
for fold in range(5):
    tr_idx, va_idx = folds != fold, folds == fold
    m = lgb.LGBMClassifier(
        objective="binary", metric="auc", n_estimators=1500,
        learning_rate=0.02, num_leaves=3, linear_tree=True, linear_lambda=100.0,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        min_child_samples=1000, reg_alpha=10.0, reg_lambda=100.0,
        n_jobs=-1, random_state=42 + fold, verbose=-1
    )
    m.fit(X_l2_tr[tr_idx], y[tr_idx], eval_set=[(X_l2_tr[va_idx], y[va_idx])], callbacks=[lgb.early_stopping(100, verbose=False)])
    lgb_l2_oof[va_idx] = m.predict_proba(X_l2_tr[va_idx])[:, 1]
    lgb_l2_test += m.predict_proba(X_l2_te)[:, 1] / 5.0
print(f"3. Context-Aware L2 LGB-Lin OOF AUC   : {roc_auc_score(y, lgb_l2_oof):.6f}", flush=True)

# 3. Blend Logit-LR + L2 XGB + L2 LGB-Lin
for w_lr, w_xgb, w_lgb in [(0.7, 0.15, 0.15), (0.6, 0.2, 0.2), (0.5, 0.25, 0.25), (0.8, 0.1, 0.1)]:
    b_oof = expit(
        w_lr * logit(np.clip(lr_oof, eps, 1 - eps))
        + w_xgb * logit(np.clip(xgb_l2_oof, eps, 1 - eps))
        + w_lgb * logit(np.clip(lgb_l2_oof, eps, 1 - eps))
    )
    print(f"   Blend ({w_lr:.2f}/{w_xgb:.2f}/{w_lgb:.2f}) OOF AUC: {roc_auc_score(y, b_oof):.6f}", flush=True)
