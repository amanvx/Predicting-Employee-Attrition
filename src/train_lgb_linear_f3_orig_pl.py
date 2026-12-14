import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

ROOT = Path(".")
train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
orig = pd.read_csv(ROOT / "data" / "orig" / "employee_attrition_hr_2026.csv")
sub_teacher = pd.read_csv(ROOT / "submissions" / "final_submission.csv")

y = (train["attrition"] == "Yes").astype(np.float64).values
y_orig = (orig["attrition"] == "Yes").astype(np.float64).values
folds = np.load(ROOT / "oof" / "folds_5skf.npy")
p_test_pl = sub_teacher["attrition"].values

num_cols = [c for c in train.select_dtypes(include=[np.number]).columns if c != "id"]
cat_cols = [c for c in train.select_dtypes(exclude=[np.number]).columns if c != "attrition"]
float_cols = [c for c in num_cols if train[c].dtype == float]

feat_cols = [c for c in train.columns if c not in ["id", "attrition"]]
X_base = train[feat_cols].copy()
X_test_base = test[feat_cols].copy()
X_orig_base = orig[feat_cols].copy()

for df in [X_base, X_test_base, X_orig_base]:
    for c in float_cols:
        df[f"{c}_floor"] = np.floor(df[c].values).astype(int)

for c in cat_cols:
    cats = sorted(pd.concat([X_base[c], X_test_base[c], X_orig_base[c]]).astype(str).unique())
    dtype = pd.CategoricalDtype(categories=cats)
    X_base[c] = X_base[c].astype(str).astype(dtype)
    X_test_base[c] = X_test_base[c].astype(str).astype(dtype)
    X_orig_base[c] = X_orig_base[c].astype(str).astype(dtype)

exact_int_cols = ["monthly_income", "commute_minutes", "age", "training_hours", "business_travel_days_per_year"]
for c in exact_int_cols:
    vc = pd.concat([train[c], test[c]]).value_counts()
    X_base[f"{c}_freq"] = train[c].map(vc).fillna(0).values
    X_test_base[f"{c}_freq"] = test[c].map(vc).fillna(0).values
    X_orig_base[f"{c}_freq"] = orig[c].map(vc).fillna(0).values

for c in ["monthly_income", "commute_minutes", "job_role", "burnout_score", "work_mode"]:
    if c in orig.columns:
        s_o = pd.DataFrame({"k": orig[c].values, "y": y_orig}).groupby("k")["y"].agg(["count", "sum"])
        m_o = (s_o["sum"] + 5.0 * y_orig.mean()) / (s_o["count"] + 5.0)
        X_base[f"{c}_orig_te"] = train[c].map(m_o).fillna(y_orig.mean()).values
        X_test_base[f"{c}_orig_te"] = test[c].map(m_o).fillna(y_orig.mean()).values
        X_orig_base[f"{c}_orig_te"] = orig[c].map(m_o).fillna(y_orig.mean()).values
        vc_o = orig[c].value_counts()
        X_base[f"{c}_orig_freq"] = train[c].map(vc_o).fillna(0).values
        X_test_base[f"{c}_orig_freq"] = test[c].map(vc_o).fillna(0).values
        X_orig_base[f"{c}_orig_freq"] = orig[c].map(vc_o).fillna(0).values

pairs_2way = [
    ("burnout_score_floor", "engagement_score_floor"),
    ("burnout_score_floor", "work_mode"),
    ("engagement_score_floor", "work_mode"),
    ("engagement_score_floor", "manager_support_score_floor"),
    ("burnout_score_floor", "work_life_balance_score_floor"),
    ("work_life_balance_score_floor", "overtime_hours_per_week_floor"),
    ("salary_hike_pct_floor", "years_since_promotion_floor"),
    ("work_mode", "commute_minutes"),
    ("work_mode", "overtime_hours_per_week_floor"),
    ("job_role", "work_mode"),
]
triples_3way = [
    ("burnout_score_floor", "engagement_score_floor", "work_mode"),
    ("burnout_score_floor", "work_life_balance_score_floor", "work_mode"),
    ("engagement_score_floor", "manager_support_score_floor", "work_mode"),
    ("burnout_score_floor", "overtime_hours_per_week_floor", "work_mode"),
]

group_specs = []
for c in exact_int_cols:
    group_specs.append((f"{c}_te", train[c].values, test[c].values, orig[c].values, 15.0))
for c1, c2 in pairs_2way:
    k_tr = (X_base[c1].astype(str) + "_" + X_base[c2].astype(str)).values
    k_te = (X_test_base[c1].astype(str) + "_" + X_test_base[c2].astype(str)).values
    k_or = (X_orig_base[c1].astype(str) + "_" + X_orig_base[c2].astype(str)).values
    group_specs.append((f"te2_{c1}_{c2}", k_tr, k_te, k_or, 20.0))
for c1, c2, c3 in triples_3way:
    k_tr = (X_base[c1].astype(str) + "_" + X_base[c2].astype(str) + "_" + X_base[c3].astype(str)).values
    k_te = (X_test_base[c1].astype(str) + "_" + X_test_base[c2].astype(str) + "_" + X_test_base[c3].astype(str)).values
    k_or = (X_orig_base[c1].astype(str) + "_" + X_orig_base[c2].astype(str) + "_" + X_orig_base[c3].astype(str)).values
    group_specs.append((f"te3_{c1}_{c2}_{c3}", k_tr, k_te, k_or, 30.0))

oof_preds = np.zeros(len(train))
test_preds = np.zeros(len(test))
t0 = time.time()

lgb_params = {
    "objective": "cross_entropy",
    "metric": "auc",
    "learning_rate": 0.025,
    "num_leaves": 5,
    "min_child_samples": 250,
    "linear_tree": True,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.50,
    "reg_alpha": 5.0,
    "reg_lambda": 30.0,
    "n_jobs": -1,
    "verbose": -1,
}

for fold in range(5):
    tr_idx = folds != fold
    va_idx = folds == fold
    other_folds = [f for f in range(5) if f != fold]
    gmean = y[tr_idx].mean()

    X_tr = X_base.iloc[tr_idx].copy()
    X_va = X_base.iloc[va_idx].copy()
    X_te = X_test_base.copy()
    X_or = X_orig_base.copy()

    tr_folds = folds[tr_idx]
    y_tr = y[tr_idx]
    for col_name, k_all, k_test, k_orig, smooth in group_specs:
        tr_te = np.zeros(tr_idx.sum())
        k_tr_all = k_all[tr_idx]
        for inf in other_folds:
            itr = tr_folds != inf
            iva = tr_folds == inf
            m_inf = y_tr[itr].mean()
            s = pd.DataFrame({"k": k_tr_all[itr], "y": y_tr[itr]}).groupby("k")["y"].agg(["count", "sum"])
            mp = (s["sum"] + smooth * m_inf) / (s["count"] + smooth)
            tr_te[iva] = pd.Series(k_tr_all[iva]).map(mp).fillna(m_inf).values
        s_full = pd.DataFrame({"k": k_tr_all, "y": y_tr}).groupby("k")["y"].agg(["count", "sum"])
        mp_full = (s_full["sum"] + smooth * gmean) / (s_full["count"] + smooth)
        X_tr[col_name] = tr_te
        X_va[col_name] = pd.Series(k_all[va_idx]).map(mp_full).fillna(gmean).values
        X_te[col_name] = pd.Series(k_test).map(mp_full).fillna(gmean).values
        X_or[col_name] = pd.Series(k_orig).map(mp_full).fillna(gmean).values

    # Combine train fold (w=1.0) + original 5,000 rows (w=2.0) + test Soft PL (w=0.50)
    X_comb = pd.concat([X_tr, X_or, X_te], axis=0, ignore_index=True)
    y_comb = np.concatenate([y_tr, y_orig, p_test_pl])
    w = np.concatenate([np.ones(len(y_tr)), np.full(len(y_orig), 2.0), np.full(len(p_test_pl), 0.50)])

    dtr = lgb.Dataset(X_comb, label=y_comb, weight=w)
    dva = lgb.Dataset(X_va, label=y[va_idx], reference=dtr)
    lgb_params["seed"] = 642 + fold
    m = lgb.train(
        lgb_params, dtr, num_boost_round=6500,
        valid_sets=[dva], callbacks=[lgb.early_stopping(120, verbose=False)]
    )
    p_va = m.predict(X_va)
    oof_preds[va_idx] = p_va
    test_preds += m.predict(X_te) / 5.0
    print(f"Fold {fold} | best_iter={m.best_iteration:4d} | AUC={roc_auc_score(y[va_idx], p_va):.6f} | elapsed={time.time()-t0:.1f}s")

full_auc = roc_auc_score(y, oof_preds)
print(f"\n[lgb_linear_f3_orig_pl] Full 5-Fold OOF AUC: {full_auc:.6f}")
np.save(ROOT / "oof" / "lgb_linear_f3_orig_pl_oof.npy", oof_preds)
np.save(ROOT / "oof" / "lgb_linear_f3_orig_pl_test.npy", test_preds)
