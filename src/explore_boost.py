import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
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
num_cols = [c for c in feat_cols if c not in cat_cols and c != "uses_ai_tools_at_work"]

# Prepare integer-coded df for LGB
X_raw = train[feat_cols].copy()
for c in cat_cols:
    cats = sorted(X_raw[c].astype(str).unique())
    X_raw[c] = X_raw[c].astype(str).map({v: i for i, v in enumerate(cats)}).astype(np.int32)
X_raw["uses_ai_tools_at_work"] = X_raw["uses_ai_tools_at_work"].astype(np.int8)

# Top 6 domain features
X_top6 = X_raw.copy()
X_top6["burnout_minus_engagement"] = X_top6["burnout_score"] - X_top6["engagement_score"]
X_top6["wellbeing_sum"] = (
    X_top6["engagement_score"] + X_top6["manager_support_score"]
    + X_top6["work_life_balance_score"] - X_top6["burnout_score"]
)
wm_explicit = train["work_mode"].astype(str).map({"Remote": 0.0, "Hybrid": 1.0, "Onsite": 2.0}).astype(np.float32)
X_top6["effective_commute"] = X_top6["commute_minutes"] * wm_explicit
X_top6["income_per_level"] = X_top6["monthly_income"] / X_top6["job_level"]
X_top6["promo_stagnation"] = X_top6["years_since_promotion"] / (X_top6["years_at_company"] + 0.5)
X_top6["ai_risk_x_no_ai"] = X_top6["perceived_ai_job_risk"] * (1.0 - X_top6["uses_ai_tools_at_work"])

def run_lgb(X_df, name, **kw):
    params = dict(
        objective="binary", metric="auc", n_estimators=10000,
        learning_rate=0.05, num_leaves=3, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.5, min_child_samples=500, reg_alpha=2.0, reg_lambda=30.0,
        n_jobs=-1, random_state=42, verbose=-1
    )
    params.update(kw)
    m = lgb.LGBMClassifier(**params)
    m.fit(
        X_df.iloc[tr_idx], y[tr_idx],
        eval_set=[(X_df.iloc[va_idx], y[va_idx])],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(250, verbose=False)],
    )
    p = m.predict_proba(X_df.iloc[va_idx])[:, 1]
    print(f"{name:45s} | iter={m.best_iteration_:5d} | Fold0 AUC={roc_auc_score(y[va_idx], p):.6f} | {time.time()-t0:.1f}s", flush=True)
    return p

p1 = run_lgb(X_raw, "1. raw | leaves=3 max_bin=511 col=0.4", max_bin=511, colsample_bytree=0.4)
p2 = run_lgb(X_top6, "2. top6 | leaves=3 max_bin=511 col=0.4", max_bin=511, colsample_bytree=0.4)
p3 = run_lgb(X_raw, "3. raw | leaves=3 cat_smooth=50 col=0.5", cat_smooth=50.0, min_data_per_group=200)

# 4. Poly-2 Logistic Regression on standardized numerics + OHE
tr_df = train[feat_cols].copy()
for c in cat_cols:
    tr_df[c] = tr_df[c].astype(str)
tr_df["uses_ai_tools_at_work"] = tr_df["uses_ai_tools_at_work"].astype(float)
pre = ColumnTransformer([
    ("num", Pipeline([("sc", StandardScaler()), ("poly", PolynomialFeatures(degree=2, include_bias=False))]), num_cols + ["uses_ai_tools_at_work"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
clf = Pipeline([("pre", pre), ("lr", LogisticRegression(C=0.5, max_iter=500, solver="lbfgs"))])
clf.fit(tr_df.iloc[tr_idx], y[tr_idx])
p_poly = clf.predict_proba(tr_df.iloc[va_idx])[:, 1]
print(f"{'4. Poly-2 LogisticRegression':45s} | Fold0 AUC={roc_auc_score(y[va_idx], p_poly):.6f} | {time.time()-t0:.1f}s", flush=True)
print(f"Blend 0.90*p1 + 0.10*p_poly                   | Fold0 AUC={roc_auc_score(y[va_idx], 0.9*p1 + 0.1*p_poly):.6f}", flush=True)
