import time
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from utils import load_raw, get_folds

t0 = time.time()
train, test, y = load_raw()
folds = get_folds(y)
tr_idx = folds != 0
va_idx = folds == 0

feat_cols = [c for c in test.columns if c != "id"]
cat_cols = [c for c in feat_cols if train[c].dtype == "object" or str(train[c].dtype) == "str"]
float_cols = [
    "salary_hike_pct", "years_at_company", "total_working_years",
    "years_since_promotion", "overtime_hours_per_week",
    "manager_support_score", "burnout_score", "engagement_score",
    "work_life_balance_score", "last_review_score", "perceived_ai_job_risk"
]

# Build staircase features: floor(x), frac(x), and check Fold 0!
X_stair = train[feat_cols].copy()
for c in cat_cols:
    cats = sorted(X_stair[c].astype(str).unique())
    X_stair[c] = X_stair[c].astype(str).map({v: i for i, v in enumerate(cats)}).astype(np.int32)
X_stair["uses_ai_tools_at_work"] = X_stair["uses_ai_tools_at_work"].astype(np.int8)

floor_cols = []
for c in float_cols:
    fl = np.floor(X_stair[c].values + 1e-6).astype(np.int32)
    X_stair[f"{c}_floor"] = fl
    X_stair[f"{c}_frac"] = (X_stair[c].values - fl).astype(np.float32)
    floor_cols.append(f"{c}_floor")

# 1. Test Logistic Regression on OHE(floor_cols + cat_cols) + raw numerics!
df_lr = train[feat_cols].copy()
for c in cat_cols:
    df_lr[c] = df_lr[c].astype(str)
for c in float_cols:
    df_lr[f"{c}_floor"] = np.floor(df_lr[c].values + 1e-6).astype(int).astype(str)
df_lr["uses_ai_tools_at_work"] = df_lr["uses_ai_tools_at_work"].astype(float)
num_lr = [c for c in feat_cols if c not in cat_cols and c != "uses_ai_tools_at_work"] + ["uses_ai_tools_at_work"]

pre = ColumnTransformer([
    ("num", StandardScaler(), num_lr),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols + floor_cols + ["job_level", "performance_rating", "stock_option_level"]),
])
lr = Pipeline([("pre", pre), ("clf", LogisticRegression(C=0.5, max_iter=500))])
lr.fit(df_lr.iloc[tr_idx], y[tr_idx])
p_lr = lr.predict_proba(df_lr.iloc[va_idx])[:, 1]
print(f"1. Staircase OHE + LogisticRegression | Fold0 AUC={roc_auc_score(y[va_idx], p_lr):.6f} | {time.time()-t0:.1f}s", flush=True)

# 2. Test XGBoost Optuna GPU with floor + frac features (treating floor_cols as categorical OR numeric)
feature_types = ["c" if c in cat_cols else "q" for c in X_stair.columns]
X_np = X_stair.values.astype(np.float32)
m = xgb.XGBClassifier(
    n_estimators=10000, learning_rate=0.03, max_depth=3, min_child_weight=167,
    subsample=0.9496, colsample_bytree=0.4484, reg_alpha=29.15, reg_lambda=20.84,
    max_bin=512, eval_metric="auc", tree_method="hist", device="cuda",
    enable_categorical=True, feature_types=feature_types, early_stopping_rounds=300, random_state=42
)
m.fit(X_np[tr_idx], y[tr_idx], eval_set=[(X_np[va_idx], y[va_idx])], verbose=False)
p_xgb = m.predict_proba(X_np[va_idx])[:, 1]
print(f"2. XGB Optuna GPU + floor/frac        | iter={m.best_iteration:4d} | Fold0 AUC={roc_auc_score(y[va_idx], p_xgb):.6f} | {time.time()-t0:.1f}s", flush=True)

# 3. Blend Staircase LR + XGB!
print(f"3. Blend 0.85*XGB + 0.15*StairLR      | Fold0 AUC={roc_auc_score(y[va_idx], 0.85*p_xgb + 0.15*p_lr):.6f}", flush=True)
