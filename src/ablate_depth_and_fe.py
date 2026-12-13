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

X_top3 = X_raw.copy()
X_top3["burnout_minus_engagement"] = X_top3["burnout_score"] - X_top3["engagement_score"]
X_top3["wellbeing_sum"] = (
    X_top3["engagement_score"] + X_top3["manager_support_score"]
    + X_top3["work_life_balance_score"] - X_top3["burnout_score"]
)
wm_map = {v: i for i, v in enumerate(sorted(train["work_mode"].astype(str).unique()))}
# Remote=2, Onsite=1, Hybrid=0 in alphabetical order; map explicitly:
wm_explicit = train["work_mode"].astype(str).map({"Remote": 0.0, "Hybrid": 1.0, "Onsite": 2.0}).astype(np.float32)
X_top3["effective_commute"] = X_top3["commute_minutes"] * wm_explicit

def test_cfg(X_df, name, num_leaves=15, max_depth=-1, mcs=200, colsample=0.8, reg_lambda=5.0, reg_alpha=1.0, lr=0.05):
    model = lgb.LGBMClassifier(
        objective="binary", metric="auc", n_estimators=5000,
        learning_rate=lr, num_leaves=num_leaves, max_depth=max_depth,
        subsample=0.8, subsample_freq=1, colsample_bytree=colsample,
        min_child_samples=mcs, reg_alpha=reg_alpha, reg_lambda=reg_lambda,
        n_jobs=-1, random_state=42, verbose=-1
    )
    model.fit(
        X_df.iloc[tr_idx], y[tr_idx],
        eval_set=[(X_df.iloc[va_idx], y[va_idx])],
        categorical_feature=raw_cat_cols,
        callbacks=[lgb.early_stopping(150, verbose=False)],
    )
    p = model.predict_proba(X_df.iloc[va_idx])[:, 1]
    auc = roc_auc_score(y[va_idx], p)
    print(f"{name:48s} | iter={model.best_iteration_:4d} | Fold0 AUC={auc:.6f}", flush=True)

test_cfg(X_raw, "raw | leaves=15 mcs=200 col=0.8 l2=5", num_leaves=15, mcs=200)
test_cfg(X_raw, "raw | leaves=10 mcs=300 col=0.6 l2=20", num_leaves=10, mcs=300, colsample=0.6, reg_lambda=20.0)
test_cfg(X_raw, "raw | leaves=7  mcs=400 col=0.6 l2=20", num_leaves=7,  mcs=400, colsample=0.6, reg_lambda=20.0)
test_cfg(X_raw, "raw | leaves=5  mcs=500 col=0.5 l2=30", num_leaves=5,  mcs=500, colsample=0.5, reg_lambda=30.0)
test_cfg(X_top3, "top3 | leaves=10 mcs=300 col=0.6 l2=20", num_leaves=10, mcs=300, colsample=0.6, reg_lambda=20.0)
test_cfg(X_top3, "top3 | leaves=7  mcs=400 col=0.6 l2=20", num_leaves=7,  mcs=400, colsample=0.6, reg_lambda=20.0)
