import time
import itertools
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from utils import load_raw, get_folds

t0 = time.time()
train, test, y = load_raw()
folds = get_folds(y)
tr_idx = folds != 0
va_idx = folds == 0

base_cols = [c for c in test.columns if c != "id"]
raw_cat_cols = [c for c in base_cols if train[c].dtype == "object" or str(train[c].dtype) == "str"]
float_stair_cols = [
    "salary_hike_pct", "years_at_company", "total_working_years",
    "years_since_promotion", "overtime_hours_per_week",
    "manager_support_score", "burnout_score", "engagement_score",
    "work_life_balance_score", "last_review_score", "perceived_ai_job_risk"
]

X_base = train[base_cols].copy()
for c in raw_cat_cols:
    cats = sorted(X_base[c].astype(str).unique())
    X_base[c] = X_base[c].astype(str).map({v: i for i, v in enumerate(cats)}).astype(np.int32)
X_base["uses_ai_tools_at_work"] = X_base["uses_ai_tools_at_work"].astype(np.int8)

# Floor representation for dense grouping
fl_df = pd.DataFrame(index=train.index)
for c in float_stair_cols:
    fl_df[c] = np.floor(train[c].values + 1e-6).astype(int).astype(str)
for c in raw_cat_cols + ["job_level", "performance_rating", "stock_option_level"]:
    fl_df[c] = train[c].astype(str)

top_stair = [
    "burnout_score", "engagement_score", "work_life_balance_score",
    "manager_support_score", "overtime_hours_per_week", "salary_hike_pct",
    "years_since_promotion", "perceived_ai_job_risk", "last_review_score",
    "work_mode", "performance_rating", "job_level"
]

pairs_2way = list(itertools.combinations(top_stair, 2))  # 66 dense 2-way pairs
triples_3way = [
    ("burnout_score", "engagement_score", "work_mode"),
    ("burnout_score", "work_life_balance_score", "work_mode"),
    ("burnout_score", "overtime_hours_per_week", "work_mode"),
    ("engagement_score", "manager_support_score", "work_mode"),
    ("burnout_score", "engagement_score", "overtime_hours_per_week"),
    ("burnout_score", "engagement_score", "work_life_balance_score"),
    ("salary_hike_pct", "years_since_promotion", "performance_rating"),
    ("work_mode", "job_role", "job_level"),
]

def compute_inner_te(group_list, smoothing=30.0):
    out = pd.DataFrame(index=train.index)
    global_mean = y[tr_idx].mean()
    inner_folds = folds[tr_idx]
    y_tr = y[tr_idx]
    for grp in group_list:
        s = fl_df[grp[0]]
        for c in grp[1:]:
            s = s + "_" + fl_df[c]
        name = "te_" + "_x_".join(grp)
        col_out = np.zeros(len(train), dtype=np.float32)
        k_tr = s.iloc[tr_idx]
        for f in [1, 2, 3, 4]:
            m_tr = inner_folds != f
            m_va = inner_folds == f
            st = pd.DataFrame({"k": k_tr.iloc[m_tr], "y": y_tr[m_tr]}).groupby("k")["y"].agg(["count", "mean"])
            sm = (st["count"] * st["mean"] + smoothing * global_mean) / (st["count"] + smoothing)
            idx_va = np.where(tr_idx)[0][m_va]
            col_out[idx_va] = s.iloc[idx_va].map(sm).fillna(global_mean).values
        st_f = pd.DataFrame({"k": k_tr, "y": y_tr}).groupby("k")["y"].agg(["count", "mean"])
        sm_f = (st_f["count"] * st_f["mean"] + smoothing * global_mean) / (st_f["count"] + smoothing)
        col_out[va_idx] = s.iloc[va_idx].map(sm_f).fillna(global_mean).values
        out[name] = col_out
    return out

print("Computing 66 2-way + 8 3-way dense floor OOF TEs...", flush=True)
te_2way = compute_inner_te(pairs_2way, smoothing=30.0)
te_3way = compute_inner_te(triples_3way, smoothing=50.0)
print(f"TE computed in {time.time()-t0:.1f}s", flush=True)

def eval_xgb(X_df, name, colsample=0.40):
    ft = ["c" if c in raw_cat_cols else "q" for c in X_df.columns]
    X_np = X_df.values.astype(np.float32)
    m = xgb.XGBClassifier(
        n_estimators=10000, learning_rate=0.03, max_depth=3, min_child_weight=167,
        subsample=0.9496, colsample_bytree=colsample, reg_alpha=29.15, reg_lambda=20.84,
        max_bin=512, eval_metric="auc", tree_method="hist", device="cuda",
        enable_categorical=True, feature_types=ft, early_stopping_rounds=300, random_state=42
    )
    m.fit(X_np[tr_idx], y[tr_idx], eval_set=[(X_np[va_idx], y[va_idx])], verbose=False)
    p = m.predict_proba(X_np[va_idx])[:, 1]
    print(f"{name:45s} | iter={m.best_iteration:4d} | Fold0 AUC={roc_auc_score(y[va_idx], p):.6f} | {time.time()-t0:.1f}s", flush=True)
    return p

p1 = eval_xgb(pd.concat([X_base, te_2way], axis=1), "1. XGB + 66 2-way floor TE", colsample=0.35)
p2 = eval_xgb(pd.concat([X_base, te_2way, te_3way], axis=1), "2. XGB + 66 2-way + 8 3-way TE", colsample=0.35)

# Also test LightGBM linear_tree=True with 66 2-way + 8 3-way TE!
X_lgb = pd.concat([X_base, te_2way, te_3way], axis=1)
m_lgb = lgb.LGBMClassifier(
    objective="binary", metric="auc", n_estimators=8000,
    learning_rate=0.025, num_leaves=4, linear_tree=True, linear_lambda=25.0,
    max_bin=511, subsample=0.85, subsample_freq=1, colsample_bytree=0.35,
    min_child_samples=600, cat_smooth=50.0, min_data_per_group=200,
    reg_alpha=5.0, reg_lambda=50.0, n_jobs=-1, random_state=42, verbose=-1
)
m_lgb.fit(
    X_lgb.iloc[tr_idx], y[tr_idx],
    eval_set=[(X_lgb.iloc[va_idx], y[va_idx])],
    categorical_feature=raw_cat_cols,
    callbacks=[lgb.early_stopping(250, verbose=False)],
)
p3 = m_lgb.predict_proba(X_lgb.iloc[va_idx])[:, 1]
print(f"{'3. LGB linear_tree + 2way/3way TE':45s} | iter={m_lgb.best_iteration_:4d} | Fold0 AUC={roc_auc_score(y[va_idx], p3):.6f} | {time.time()-t0:.1f}s", flush=True)
print(f"   50/50 Blend (XGB_TE + LGB_Lin_TE)          | Fold0 AUC={roc_auc_score(y[va_idx], 0.5*p2 + 0.5*p3):.6f}", flush=True)
