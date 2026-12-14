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

X_tr_base = train[base_cols].copy()
X_te_base = test[base_cols].copy()
for c in raw_cat_cols:
    cats = sorted(X_tr_base[c].astype(str).unique())
    cmap = {v: i for i, v in enumerate(cats)}
    X_tr_base[c] = X_tr_base[c].astype(str).map(cmap).astype(np.int32)
    X_te_base[c] = X_te_base[c].astype(str).map(cmap).fillna(-1).astype(np.int32)
X_tr_base["uses_ai_tools_at_work"] = X_tr_base["uses_ai_tools_at_work"].astype(np.int8)
X_te_base["uses_ai_tools_at_work"] = X_te_base["uses_ai_tools_at_work"].astype(np.int8)

fl_tr = pd.DataFrame(index=train.index)
fl_te = pd.DataFrame(index=test.index)
for c in float_stair_cols:
    fl_tr[c] = np.floor(train[c].values + 1e-6).astype(int).astype(str)
    fl_te[c] = np.floor(test[c].values + 1e-6).astype(int).astype(str)
for c in raw_cat_cols + ["commute_minutes"]:
    fl_tr[c] = train[c].astype(str)
    fl_te[c] = test[c].astype(str)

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

tr_pair_keys = {f"{c1}_{c2}": (fl_tr[c1] + "_" + fl_tr[c2]) for c1, c2 in pairs}
te_pair_keys = {f"{c1}_{c2}": (fl_te[c1] + "_" + fl_te[c2]) for c1, c2 in pairs}
te_names = [f"te_{c1}_{c2}" for c1, c2 in pairs]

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
    "colsample_bytree": 0.42,
    "min_child_samples": 600,
    "cat_smooth": 50.0,
    "min_data_per_group": 200,
    "reg_alpha": 4.0,
    "reg_lambda": 40.0,
    "n_jobs": -1,
    "random_state": 42,
    "verbose": -1,
}

for fold in range(5):
    tr_idx = folds != fold
    va_idx = folds == fold
    y_tr = y[tr_idx]
    global_mean = float(y_tr.mean())
    inner_folds = folds[tr_idx]
    other_folds = sorted(np.unique(inner_folds))

    te_tr_cols = np.zeros((tr_idx.sum(), len(pairs)), dtype=np.float32)
    te_va_cols = np.zeros((va_idx.sum(), len(pairs)), dtype=np.float32)
    te_test_cols = np.zeros((len(test), len(pairs)), dtype=np.float32)

    for j, (c1, c2) in enumerate(pairs):
        pname = f"{c1}_{c2}"
        s_tr_full = tr_pair_keys[pname].iloc[tr_idx]
        s_va = tr_pair_keys[pname].iloc[va_idx]
        s_test = te_pair_keys[pname]

        for inf in other_folds:
            m_in_tr = inner_folds != inf
            m_in_va = inner_folds == inf
            st = pd.DataFrame({"k": s_tr_full.iloc[m_in_tr], "y": y_tr[m_in_tr]}).groupby("k")["y"].agg(["count", "mean"])
            sm = (st["count"] * st["mean"] + 30.0 * global_mean) / (st["count"] + 30.0)
            te_tr_cols[m_in_va, j] = s_tr_full.iloc[m_in_va].map(sm).fillna(global_mean).values

        st_f = pd.DataFrame({"k": s_tr_full, "y": y_tr}).groupby("k")["y"].agg(["count", "mean"])
        sm_f = (st_f["count"] * st_f["mean"] + 30.0 * global_mean) / (st_f["count"] + 30.0)
        te_va_cols[:, j] = s_va.map(sm_f).fillna(global_mean).values
        te_test_cols[:, j] = s_test.map(sm_f).fillna(global_mean).values

    X_f_tr = pd.concat([X_tr_base.iloc[tr_idx].reset_index(drop=True), pd.DataFrame(te_tr_cols, columns=te_names)], axis=1)
    X_f_va = pd.concat([X_tr_base.iloc[va_idx].reset_index(drop=True), pd.DataFrame(te_va_cols, columns=te_names)], axis=1)
    X_f_te = pd.concat([X_te_base.reset_index(drop=True), pd.DataFrame(te_test_cols, columns=te_names)], axis=1)

    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_f_tr, y_tr,
        eval_set=[(X_f_va, y[va_idx])],
        categorical_feature=raw_cat_cols,
        callbacks=[lgb.early_stopping(250, verbose=False)],
    )
    oof[va_idx] = model.predict_proba(X_f_va)[:, 1]
    test_preds += model.predict_proba(X_f_te)[:, 1] / 5.0
    fold_auc = roc_auc_score(y[va_idx], oof[va_idx])
    print(f"Fold {fold} | best_iter={model.best_iteration_:4d} | AUC={fold_auc:.6f} | elapsed={time.time()-t0:.1f}s", flush=True)

save_predictions("lgb_linear_2way_te", oof, test_preds, test["id"].values, y)
