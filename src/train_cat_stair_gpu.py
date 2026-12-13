import time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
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

floor_cols = []
for df in (train, test):
    for c in raw_cat_cols:
        df[c] = df[c].astype(str)
    for c in float_stair_cols:
        fl = np.floor(df[c].values + 1e-6).astype(int)
        df[f"{c}_floor"] = pd.Series(fl, index=df.index).astype(str)
        df[f"{c}_frac"] = (df[c].values - fl).astype(np.float32)
    df["uses_ai_tools_at_work"] = df["uses_ai_tools_at_work"].astype(np.int8)

floor_cols = [f"{c}_floor" for c in float_stair_cols]
all_cat_cols = raw_cat_cols + floor_cols
use_cols = base_cols + floor_cols + [f"{c}_frac" for c in float_stair_cols]

X = train[use_cols]
X_test = test[use_cols]

oof = np.zeros(len(train), dtype=np.float64)
test_preds = np.zeros(len(test), dtype=np.float64)
test_pool = Pool(X_test, cat_features=all_cat_cols)

for fold in range(5):
    tr_idx = folds != fold
    va_idx = folds == fold
    tr_pool = Pool(X.iloc[tr_idx], y[tr_idx], cat_features=all_cat_cols)
    va_pool = Pool(X.iloc[va_idx], y[va_idx], cat_features=all_cat_cols)

    model = CatBoostClassifier(
        iterations=10000,
        learning_rate=0.05,
        depth=3,
        l2_leaf_reg=82.5,
        random_strength=2.91,
        bagging_temperature=1.20,
        border_count=128,
        eval_metric="AUC",
        task_type="GPU",
        random_seed=42 + fold,
        verbose=2500,
    )
    model.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=300, verbose=2500)
    oof[va_idx] = model.predict_proba(va_pool)[:, 1]
    test_preds += model.predict_proba(test_pool)[:, 1] / 5.0
    fold_auc = roc_auc_score(y[va_idx], oof[va_idx])
    print(f"Fold {fold} | best_iter={model.get_best_iteration():4d} | AUC={fold_auc:.6f} | elapsed={time.time()-t0:.1f}s", flush=True)

save_predictions("cat_stair_gpu_d3", oof, test_preds, test["id"].values, y)
