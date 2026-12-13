import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from utils import load_raw, get_folds, save_predictions

t0 = time.time()
train, test, y = load_raw()
folds = get_folds(y)

base_cols = [c for c in test.columns if c != "id"]
raw_cat_cols = [c for c in base_cols if train[c].dtype == "object" or str(train[c].dtype) == "str"]
float_stair_cols = [
    "salary_hike_pct", "years_at_company", "total_working_years",
    "years_since_promotion", "overtime_hours_per_week",
    "manager_support_score", "burnout_score", "engagement_score",
    "work_life_balance_score", "last_review_score", "perceived_ai_job_risk"
]

floor_cols = [f"{c}_floor" for c in float_stair_cols]
frac_cols = [f"{c}_frac" for c in float_stair_cols]

for c in raw_cat_cols:
    cats = sorted(train[c].astype(str).unique())
    cmap = {v: i for i, v in enumerate(cats)}
    train[c] = train[c].astype(str).map(cmap).astype(np.int32)
    test[c] = test[c].astype(str).map(cmap).fillna(-1).astype(np.int32)

for c in float_stair_cols:
    fl_tr = np.floor(train[c].values + 1e-6).astype(np.int32)
    fl_te = np.floor(test[c].values + 1e-6).astype(np.int32)
    # Shift to non-negative for LightGBM categoricals
    min_fl = int(min(fl_tr.min(), fl_te.min()))
    train[f"{c}_floor"] = (fl_tr - min_fl).astype(np.int32)
    test[f"{c}_floor"] = (fl_te - min_fl).astype(np.int32)
    train[f"{c}_frac"] = (train[c].values - fl_tr).astype(np.float32)
    test[f"{c}_frac"] = (test[c].values - fl_te).astype(np.float32)

train["uses_ai_tools_at_work"] = train["uses_ai_tools_at_work"].astype(np.int8)
test["uses_ai_tools_at_work"] = test["uses_ai_tools_at_work"].astype(np.int8)

use_cols = base_cols + floor_cols + frac_cols
all_cat_cols = raw_cat_cols + floor_cols
X = train[use_cols]
X_test = test[use_cols]

oof = np.zeros(len(train), dtype=np.float64)
test_preds = np.zeros(len(test), dtype=np.float64)

params = {
    "objective": "binary",
    "metric": "auc",
    "n_estimators": 8000,
    "learning_rate": 0.025,
    "num_leaves": 4,
    "linear_tree": True,
    "linear_lambda": 20.0,
    "max_bin": 511,
    "subsample": 0.85,
    "subsample_freq": 1,
    "colsample_bytree": 0.45,
    "min_child_samples": 600,
    "cat_smooth": 50.0,
    "min_data_per_group": 200,
    "reg_alpha": 3.0,
    "reg_lambda": 40.0,
    "n_jobs": -1,
    "random_state": 42,
    "verbose": -1,
}

for fold in range(5):
    tr_idx = folds != fold
    va_idx = folds == fold
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X.iloc[tr_idx], y[tr_idx],
        eval_set=[(X.iloc[va_idx], y[va_idx])],
        categorical_feature=all_cat_cols,
        callbacks=[lgb.early_stopping(250, verbose=False)],
    )
    oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
    test_preds += model.predict_proba(X_test)[:, 1] / 5.0
    fold_auc = roc_auc_score(y[va_idx], oof[va_idx])
    print(f"Fold {fold} | best_iter={model.best_iteration_:4d} | AUC={fold_auc:.6f} | elapsed={time.time()-t0:.1f}s", flush=True)

save_predictions("lgb_stair_linear_l4", oof, test_preds, test["id"].values, y)
