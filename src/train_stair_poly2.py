import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from scipy.sparse import hstack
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

# Top staircase + cat columns for 2-way sparse interaction
top_inter_cols = [
    "work_mode", "job_level", "performance_rating", "stock_option_level",
    "engagement_score_floor", "burnout_score_floor", "manager_support_score_floor",
    "work_life_balance_score_floor", "overtime_hours_per_week_floor", "salary_hike_pct_floor",
    "years_since_promotion_floor", "perceived_ai_job_risk_floor"
]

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
    sc = StandardScaler()
    Xn_tr = sc.fit_transform(train.loc[tr_idx, num_lr])
    Xn_va = sc.transform(train.loc[va_idx, num_lr])
    Xn_te = sc.transform(test[num_lr])

    ohe_all = OneHotEncoder(handle_unknown="ignore")
    Xc_tr = ohe_all.fit_transform(train.loc[tr_idx, ohe_cols].astype(str))
    Xc_va = ohe_all.transform(train.loc[va_idx, ohe_cols].astype(str))
    Xc_te = ohe_all.transform(test[ohe_cols].astype(str))

    ohe_inter = OneHotEncoder(handle_unknown="ignore")
    Xi_tr = ohe_inter.fit_transform(train.loc[tr_idx, top_inter_cols].astype(str))
    Xi_va = ohe_inter.transform(train.loc[va_idx, top_inter_cols].astype(str))
    Xi_te = ohe_inter.transform(test[top_inter_cols].astype(str))

    poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    Xp_tr = poly.fit_transform(Xi_tr)
    Xp_va = poly.transform(Xi_va)
    Xp_te = poly.transform(Xi_te)

    X_tr_f = hstack([Xn_tr, Xc_tr, Xp_tr]).tocsr()
    X_va_f = hstack([Xn_va, Xc_va, Xp_va]).tocsr()
    X_te_f = hstack([Xn_te, Xc_te, Xp_te]).tocsr()

    clf = LogisticRegression(C=0.05, max_iter=300, solver="lbfgs")
    clf.fit(X_tr_f, y[tr_idx])
    oof[va_idx] = clf.predict_proba(X_va_f)[:, 1]
    test_preds += clf.predict_proba(X_te_f)[:, 1] / 5.0
    print(f"Fold {fold} | n_feats={X_tr_f.shape[1]} | AUC={roc_auc_score(y[va_idx], oof[va_idx]):.6f} | {time.time()-t0:.1f}s", flush=True)

save_predictions("staircase_poly2_lr", oof, test_preds, test["id"].values, y)
