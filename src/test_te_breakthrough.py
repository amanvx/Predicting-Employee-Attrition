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

# Base ordinal df
X_base = train[feat_cols].copy()
for c in cat_cols:
    cats = sorted(X_base[c].astype(str).unique())
    X_base[c] = X_base[c].astype(str).map({v: i for i, v in enumerate(cats)}).astype(np.int32)
X_base["uses_ai_tools_at_work"] = X_base["uses_ai_tools_at_work"].astype(np.int8)

# Compute inner-CV OOF target encoding strictly inside tr_idx (4-fold inner) for tr_idx, and full tr_idx for va_idx!
# Wait: for Fold 0 test, we can use folds 1..4 as inner folds so there is ZERO leakage into va_idx (Fold 0)!
def add_inner_te(df_src, cols_or_pairs, smoothing=20.0):
    global_mean = y[tr_idx].mean()
    out = pd.DataFrame(index=df_src.index)
    inner_folds = folds[tr_idx]
    for item in cols_or_pairs:
        if isinstance(item, tuple):
            name = "_x_".join(item)
            s = df_src[item[0]].astype(str)
            for c in item[1:]:
                s = s + "_" + df_src[c].astype(str)
        else:
            name = item
            s = df_src[item].astype(str)

        te_col = np.zeros(len(df_src), dtype=np.float32)
        # Inner OOF for tr_idx
        s_tr = s.iloc[tr_idx]
        y_tr = y[tr_idx]
        for f in [1, 2, 3, 4]:
            m_tr = inner_folds != f
            m_va = inner_folds == f
            stats = pd.DataFrame({"k": s_tr.iloc[m_tr], "y": y_tr[m_tr]}).groupby("k")["y"].agg(["count", "mean"])
            sm = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
            idx_va = np.where(tr_idx)[0][m_va]
            te_col[idx_va] = s.iloc[idx_va].map(sm).fillna(global_mean).values

        # Full tr_idx -> va_idx
        stats_full = pd.DataFrame({"k": s_tr, "y": y_tr}).groupby("k")["y"].agg(["count", "mean"])
        sm_full = (stats_full["count"] * stats_full["mean"] + smoothing * global_mean) / (stats_full["count"] + smoothing)
        te_col[va_idx] = s.iloc[va_idx].map(sm_full).fillna(global_mean).values
        out[f"te_{name}"] = te_col
    return out

# Top discrete/numeric features & pairs
top_singles = [
    "engagement_score", "burnout_score", "manager_support_score",
    "work_life_balance_score", "salary_hike_pct", "overtime_hours_per_week",
    "years_since_promotion", "perceived_ai_job_risk", "commute_minutes",
    "last_review_score", "work_mode", "job_role", "department",
    "performance_rating", "job_level", "age", "stock_option_level"
]
top_pairs = [
    ("engagement_score", "burnout_score"),
    ("engagement_score", "work_mode"),
    ("burnout_score", "work_mode"),
    ("burnout_score", "work_life_balance_score"),
    ("engagement_score", "manager_support_score"),
    ("work_mode", "overtime_hours_per_week"),
    ("work_mode", "commute_minutes"),
    ("salary_hike_pct", "performance_rating"),
    ("work_mode", "job_role"),
    ("job_role", "job_level"),
]

print("Computing leak-free inner TE features...", flush=True)
te_singles_df = add_inner_te(train, top_singles, smoothing=30.0)
te_pairs_df = add_inner_te(train, top_pairs, smoothing=30.0)

def eval_lgb(X_df, name, num_leaves=3, colsample=0.45, mcs=600, lr=0.04):
    m = lgb.LGBMClassifier(
        objective="binary", metric="auc", n_estimators=12000,
        learning_rate=lr, num_leaves=num_leaves, subsample=0.8, subsample_freq=1,
        colsample_bytree=colsample, min_child_samples=mcs, cat_smooth=50.0,
        min_data_per_group=200, reg_alpha=3.0, reg_lambda=40.0,
        n_jobs=-1, random_state=42, verbose=-1
    )
    m.fit(
        X_df.iloc[tr_idx], y[tr_idx],
        eval_set=[(X_df.iloc[va_idx], y[va_idx])],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(250, verbose=False)],
    )
    p = m.predict_proba(X_df.iloc[va_idx])[:, 1]
    print(f"{name:45s} | iter={m.best_iteration_:5d} | Fold0 AUC={roc_auc_score(y[va_idx], p):.6f} | {time.time()-t0:.1f}s", flush=True)

eval_lgb(pd.concat([X_base, te_singles_df], axis=1), "1. raw + TE(top_singles) leaves=3")
eval_lgb(pd.concat([X_base, te_singles_df, te_pairs_df], axis=1), "2. raw + TE(singles+pairs) leaves=3")
eval_lgb(pd.concat([X_base, te_singles_df, te_pairs_df], axis=1), "3. raw + TE(singles+pairs) leaves=15", num_leaves=15, mcs=300)
eval_lgb(pd.concat([X_base, te_singles_df, te_pairs_df], axis=1), "4. raw + TE(singles+pairs) leaves=31", num_leaves=31, mcs=200)
