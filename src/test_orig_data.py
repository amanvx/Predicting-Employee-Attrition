import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from utils import load_raw, get_folds

train, test, y = load_raw()
orig = pd.read_csv("data/orig/employee_attrition_hr_2026.csv")
y_orig = (orig["attrition"] == "Yes").astype(np.int8).values
orig = orig.drop(columns=["attrition", "employee_id"])

folds = get_folds(y)
tr_idx = folds != 0
va_idx = folds == 0

feat_cols = [c for c in test.columns if c != "id"]
cat_cols = [c for c in feat_cols if train[c].dtype == "object" or str(train[c].dtype) == "str"]

for c in cat_cols:
    cats = sorted(train[c].astype(str).unique())
    cmap = {v: i for i, v in enumerate(cats)}
    train[c] = train[c].astype(str).map(cmap).astype(np.int32)
    orig[c] = orig[c].astype(str).map(cmap).fillna(-1).astype(np.int32)

train["uses_ai_tools_at_work"] = train["uses_ai_tools_at_work"].astype(np.int8)
orig["uses_ai_tools_at_work"] = orig["uses_ai_tools_at_work"].astype(np.int8)

X_tr_base = train[feat_cols].values.astype(np.float32)
X_orig = orig[feat_cols].values.astype(np.float32)
feature_types = ["c" if c in cat_cols else "q" for c in feat_cols]

params = {
    "n_estimators": 10000,
    "learning_rate": 0.03,
    "max_depth": 3,
    "min_child_weight": 167,
    "subsample": 0.9496,
    "colsample_bytree": 0.4484,
    "reg_alpha": 29.15,
    "reg_lambda": 20.84,
    "max_bin": 512,
    "eval_metric": "auc",
    "tree_method": "hist",
    "device": "cuda",
    "enable_categorical": True,
    "feature_types": feature_types,
    "early_stopping_rounds": 300,
    "random_state": 42,
}

# 1. Baseline (no orig)
m1 = xgb.XGBClassifier(**params)
m1.fit(X_tr_base[tr_idx], y[tr_idx], eval_set=[(X_tr_base[va_idx], y[va_idx])], verbose=False)
p1 = m1.predict_proba(X_tr_base[va_idx])[:, 1]
print(f"1. No orig          | iter={m1.best_iteration:4d} | Fold0 AUC={roc_auc_score(y[va_idx], p1):.6f}", flush=True)

# 2. Concat orig (1x)
X_cat = np.vstack([X_tr_base[tr_idx], X_orig])
y_cat = np.concatenate([y[tr_idx], y_orig])
m2 = xgb.XGBClassifier(**params)
m2.fit(X_cat, y_cat, eval_set=[(X_tr_base[va_idx], y[va_idx])], verbose=False)
p2 = m2.predict_proba(X_tr_base[va_idx])[:, 1]
print(f"2. + orig (1x)      | iter={m2.best_iteration:4d} | Fold0 AUC={roc_auc_score(y[va_idx], p2):.6f}", flush=True)

# 3. Concat orig (5x weight)
sw = np.concatenate([np.ones(tr_idx.sum()), np.full(len(y_orig), 5.0)])
m3 = xgb.XGBClassifier(**params)
m3.fit(X_cat, y_cat, sample_weight=sw, eval_set=[(X_tr_base[va_idx], y[va_idx])], verbose=False)
p3 = m3.predict_proba(X_tr_base[va_idx])[:, 1]
print(f"3. + orig (5x wt)   | iter={m3.best_iteration:4d} | Fold0 AUC={roc_auc_score(y[va_idx], p3):.6f}", flush=True)
