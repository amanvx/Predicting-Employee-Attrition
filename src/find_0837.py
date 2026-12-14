import time
import numpy as np
import pandas as pd
import xgboost as xgb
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

# Build base ordinal df
X_base = train[base_cols].copy()
for c in raw_cat_cols:
    cats = sorted(X_base[c].astype(str).unique())
    X_base[c] = X_base[c].astype(str).map({v: i for i, v in enumerate(cats)}).astype(np.int32)
X_base["uses_ai_tools_at_work"] = X_base["uses_ai_tools_at_work"].astype(np.int8)

# Build floor strings on train for clean 2-way floor interactions
fl_df = pd.DataFrame(index=train.index)
for c in float_stair_cols:
    fl_df[c] = np.floor(train[c].values + 1e-6).astype(int)
for c in raw_cat_cols:
    fl_df[c] = train[c].astype(str)

pairs = [
    ("burnout_score", "engagement_score"),
    ("burnout_score", "work_mode"),
    ("engagement_score", "work_mode"),
    ("engagement_score", "manager_support_score"),
    ("burnout_score", "work_life_balance_score"),
    ("work_life_balance_score", "overtime_hours_per_week"),
    ("salary_hike_pct", "years_since_promotion"),
    ("work_mode", "commute_minutes"),
    ("work_mode", "overtime_hours_per_week"),
    ("job_role", "work_mode"),
]

# Leak-free inner-CV OOF TE for 2-way floor pairs
te_df = pd.DataFrame(index=train.index)
global_mean = y[tr_idx].mean()
inner_folds = folds[tr_idx]
y_tr = y[tr_idx]

for c1, c2 in pairs:
    s1 = fl_df[c1].astype(str) if c1 in fl_df.columns else train[c1].astype(str)
    s2 = fl_df[c2].astype(str) if c2 in fl_df.columns else train[c2].astype(str)
    key = s1 + "_" + s2
    col_out = np.zeros(len(train), dtype=np.float32)
    k_tr = key.iloc[tr_idx]
    for f in [1, 2, 3, 4]:
        m_tr = inner_folds != f
        m_va = inner_folds == f
        st = pd.DataFrame({"k": k_tr.iloc[m_tr], "y": y_tr[m_tr]}).groupby("k")["y"].agg(["count", "mean"])
        sm = (st["count"] * st["mean"] + 30.0 * global_mean) / (st["count"] + 30.0)
        idx_va = np.where(tr_idx)[0][m_va]
        col_out[idx_va] = key.iloc[idx_va].map(sm).fillna(global_mean).values
    st_f = pd.DataFrame({"k": k_tr, "y": y_tr}).groupby("k")["y"].agg(["count", "mean"])
    sm_f = (st_f["count"] * st_f["mean"] + 30.0 * global_mean) / (st_f["count"] + 30.0)
    col_out[va_idx] = key.iloc[va_idx].map(sm_f).fillna(global_mean).values
    te_df[f"te_{c1}_{c2}"] = col_out

def eval_xgb(X_df, cat_list, name, **kw):
    ft = ["c" if c in cat_list else "q" for c in X_df.columns]
    X_np = X_df.values.astype(np.float32)
    params = dict(
        n_estimators=10000, learning_rate=0.03, max_depth=3, min_child_weight=167,
        subsample=0.9496, colsample_bytree=0.4484, reg_alpha=29.15, reg_lambda=20.84,
        max_bin=512, eval_metric="auc", tree_method="hist", device="cuda",
        enable_categorical=True, feature_types=ft, early_stopping_rounds=300, random_state=42
    )
    params.update(kw)
    m = xgb.XGBClassifier(**params)
    m.fit(X_np[tr_idx], y[tr_idx], eval_set=[(X_np[va_idx], y[va_idx])], verbose=False)
    p = m.predict_proba(X_np[va_idx])[:, 1]
    print(f"{name:46s} | iter={m.best_iteration:4d} | Fold0 AUC={roc_auc_score(y[va_idx], p):.6f} | {time.time()-t0:.1f}s", flush=True)

eval_xgb(X_base, raw_cat_cols, "1. Baseline xgb_optuna_gpu")
eval_xgb(pd.concat([X_base, te_df], axis=1), raw_cat_cols, "2. + 2-way floor OOF_TE")
eval_xgb(X_base, raw_cat_cols, "3. depth=5 mcw=1000 alpha=40 lam=100", max_depth=5, min_child_weight=1000, reg_alpha=40.0, reg_lambda=100.0)
eval_xgb(X_base, raw_cat_cols, "4. depth=6 mcw=1500 alpha=50 lam=150", max_depth=6, min_child_weight=1500, reg_alpha=50.0, reg_lambda=150.0)
eval_xgb(X_base, raw_cat_cols, "5. depth=3 max_bin=1024 col=0.30", max_depth=3, max_bin=1024, colsample_bytree=0.30)
