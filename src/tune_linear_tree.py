import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from utils import load_raw, get_folds

t0 = time.time()
train, test, y = load_raw()
folds = get_folds(y)
tr_idx = folds != 0
va_idx = folds == 0

feat_cols = [c for c in test.columns if c != "id"]
cat_cols = [c for c in feat_cols if train[c].dtype == "object" or str(train[c].dtype) == "str"]

X = train[feat_cols].copy()
for c in cat_cols:
    cats = sorted(X[c].astype(str).unique())
    X[c] = X[c].astype(str).map({v: i for i, v in enumerate(cats)}).astype(np.int32)
X["uses_ai_tools_at_work"] = X["uses_ai_tools_at_work"].astype(np.int8)

def test_lt(name, **kw):
    params = dict(
        objective="binary", metric="auc", n_estimators=6000,
        learning_rate=0.03, num_leaves=4, linear_tree=True, linear_lambda=25.0,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.45,
        min_child_samples=600, cat_smooth=50.0, min_data_per_group=200,
        reg_alpha=3.0, reg_lambda=40.0, n_jobs=-1, random_state=42, verbose=-1
    )
    params.update(kw)
    m = lgb.LGBMClassifier(**params)
    m.fit(
        X.iloc[tr_idx], y[tr_idx],
        eval_set=[(X.iloc[va_idx], y[va_idx])],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )
    p = m.predict_proba(X.iloc[va_idx])[:, 1]
    print(f"{name:48s} | iter={m.best_iteration_:4d} | Fold0 AUC={roc_auc_score(y[va_idx], p):.6f} | {time.time()-t0:.1f}s", flush=True)

test_lt("1. leaves=2, l_lam=50, col=0.6", num_leaves=2, linear_lambda=50.0, colsample_bytree=0.6)
test_lt("2. leaves=3, l_lam=50, col=0.6", num_leaves=3, linear_lambda=50.0, colsample_bytree=0.6)
test_lt("3. leaves=4, l_lam=100, col=0.7, max_bin=511", num_leaves=4, linear_lambda=100.0, colsample_bytree=0.7, max_bin=511)
test_lt("4. leaves=6, l_lam=100, col=0.6, mcs=800", num_leaves=6, linear_lambda=100.0, colsample_bytree=0.6, min_child_samples=800)
