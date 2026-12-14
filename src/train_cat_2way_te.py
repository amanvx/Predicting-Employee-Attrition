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

fl_tr = pd.DataFrame(index=train.index)
fl_te = pd.DataFrame(index=test.index)
for c in raw_cat_cols:
    train[c] = train[c].astype(str)
    test[c] = test[c].astype(str)
    fl_tr[c] = train[c]
    fl_te[c] = test[c]
for c in float_stair_cols:
    fl_tr[c] = np.floor(train[c].values + 1e-6).astype(int).astype(str)
    fl_te[c] = np.floor(test[c].values + 1e-6).astype(int).astype(str)
    train[f"{c}_floor"] = fl_tr[c]
    test[f"{c}_floor"] = fl_te[c]
fl_tr["commute_minutes"] = train["commute_minutes"].astype(str)
fl_te["commute_minutes"] = test["commute_minutes"].astype(str)
train["uses_ai_tools_at_work"] = train["uses_ai_tools_at_work"].astype(np.int8)
test["uses_ai_tools_at_work"] = test["uses_ai_tools_at_work"].astype(np.int8)

floor_cols = [f"{c}_floor" for c in float_stair_cols]
all_cat_cols = raw_cat_cols + floor_cols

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

use_base = base_cols + floor_cols
oof = np.zeros(len(train), dtype=np.float64)
test_preds = np.zeros(len(test), dtype=np.float64)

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

    X_f_tr = pd.concat([train.loc[tr_idx, use_base].reset_index(drop=True), pd.DataFrame(te_tr_cols, columns=te_names)], axis=1)
    X_f_va = pd.concat([train.loc[va_idx, use_base].reset_index(drop=True), pd.DataFrame(te_va_cols, columns=te_names)], axis=1)
    X_f_te = pd.concat([test[use_base].reset_index(drop=True), pd.DataFrame(te_test_cols, columns=te_names)], axis=1)

    tr_pool = Pool(X_f_tr, y_tr, cat_features=all_cat_cols)
    va_pool = Pool(X_f_va, y[va_idx], cat_features=all_cat_cols)
    te_pool = Pool(X_f_te, cat_features=all_cat_cols)

    model = CatBoostClassifier(
        iterations=10000, learning_rate=0.05, depth=3, l2_leaf_reg=82.5,
        random_strength=2.91, bagging_temperature=1.20, border_count=128,
        eval_metric="AUC", task_type="GPU", random_seed=42 + fold, verbose=2500
    )
    model.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=300, verbose=2500)
    oof[va_idx] = model.predict_proba(va_pool)[:, 1]
    test_preds += model.predict_proba(te_pool)[:, 1] / 5.0
    print(f"Fold {fold} | best_iter={model.get_best_iteration():4d} | AUC={roc_auc_score(y[va_idx], oof[va_idx]):.6f} | elapsed={time.time()-t0:.1f}s", flush=True)

save_predictions("cat_2way_floor_te", oof, test_preds, test["id"].values, y)
