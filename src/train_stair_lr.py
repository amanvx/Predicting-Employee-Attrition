import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from utils import load_raw, get_folds, save_predictions

t0 = time.time()
train, test, y = load_raw()
folds = get_folds(y)

feat_cols = [c for c in test.columns if c != "id"]
cat_cols = [c for c in feat_cols if train[c].dtype == "object" or str(train[c].dtype) == "str"]
float_cols = [
    "salary_hike_pct", "years_at_company", "total_working_years",
    "years_since_promotion", "overtime_hours_per_week",
    "manager_support_score", "burnout_score", "engagement_score",
    "work_life_balance_score", "last_review_score", "perceived_ai_job_risk"
]

floor_cols = []
for df in (train, test):
    for c in cat_cols:
        df[c] = df[c].astype(str)
    for c in float_cols:
        df[f"{c}_floor"] = np.floor(df[c].values + 1e-6).astype(int).astype(str)
    df["uses_ai_tools_at_work"] = df["uses_ai_tools_at_work"].astype(float)

floor_cols = [f"{c}_floor" for c in float_cols]
num_lr = [c for c in feat_cols if c not in cat_cols and c != "uses_ai_tools_at_work"] + ["uses_ai_tools_at_work"]
ohe_cols = cat_cols + floor_cols + ["job_level", "performance_rating", "stock_option_level", "num_prior_companies"]

oof = np.zeros(len(train), dtype=np.float64)
test_preds = np.zeros(len(test), dtype=np.float64)

for fold in range(5):
    tr_idx, va_idx = folds != fold, folds == fold
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_lr),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ohe_cols),
    ])
    clf = Pipeline([("pre", pre), ("lr", LogisticRegression(C=0.5, max_iter=500))])
    clf.fit(train.iloc[tr_idx], y[tr_idx])
    oof[va_idx] = clf.predict_proba(train.iloc[va_idx])[:, 1]
    test_preds += clf.predict_proba(test)[:, 1] / 5.0
    print(f"Fold {fold} | AUC={roc_auc_score(y[va_idx], oof[va_idx]):.6f} | {time.time()-t0:.1f}s", flush=True)

save_predictions("staircase_lr", oof, test_preds, test["id"].values, y)
