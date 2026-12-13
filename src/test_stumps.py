import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from utils import load_raw, get_folds

train, test, y = load_raw()
folds = get_folds(y)
tr_idx = folds != 0
va_idx = folds == 0

raw_feat_cols = [c for c in test.columns if c != "id"]
raw_cat_cols = [c for c in raw_feat_cols if train[c].dtype == "object" or str(train[c].dtype) == "str"]

X_raw = train[raw_feat_cols].copy()
for c in raw_cat_cols:
    cats = sorted(X_raw[c].astype(str).unique())
    X_raw[c] = X_raw[c].astype(str).map({v: i for i, v in enumerate(cats)}).astype(np.int32)
X_raw["uses_ai_tools_at_work"] = X_raw["uses_ai_tools_at_work"].astype(np.int8)

def test_cfg(num_leaves, mcs=500, colsample=0.5, reg_lambda=30.0, lr=0.05, n_est=8000):
    model = lgb.LGBMClassifier(
        objective="binary", metric="auc", n_estimators=n_est,
        learning_rate=lr, num_leaves=num_leaves,
        subsample=0.8, subsample_freq=1, colsample_bytree=colsample,
        min_child_samples=mcs, reg_alpha=2.0, reg_lambda=reg_lambda,
        n_jobs=-1, random_state=42, verbose=-1
    )
    model.fit(
        X_raw.iloc[tr_idx], y[tr_idx],
        eval_set=[(X_raw.iloc[va_idx], y[va_idx])],
        categorical_feature=raw_cat_cols,
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )
    p = model.predict_proba(X_raw.iloc[va_idx])[:, 1]
    auc = roc_auc_score(y[va_idx], p)
    print(f"leaves={num_leaves:2d} mcs={mcs} col={colsample} l2={reg_lambda} | iter={model.best_iteration_:4d} | Fold0 AUC={auc:.6f}", flush=True)

test_cfg(2, mcs=500, colsample=0.5, reg_lambda=30.0)
test_cfg(3, mcs=500, colsample=0.5, reg_lambda=30.0)
test_cfg(4, mcs=500, colsample=0.5, reg_lambda=30.0)
test_cfg(4, mcs=800, colsample=0.4, reg_lambda=50.0)
