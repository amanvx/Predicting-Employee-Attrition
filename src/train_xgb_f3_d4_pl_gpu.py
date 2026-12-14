import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
import xgboost as xgb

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

X_base = train.drop(columns=["id", "attrition"]).copy()
X_test_base = test.drop(columns=["id"]).copy()

for c in cat_cols:
    cats = sorted(X_base[c].astype(str).unique())
    cmap = {v: i for i, v in enumerate(cats)}
    X_base[c] = X_base[c].astype(str).map(cmap).astype(np.int32)
    X_test_base[c] = X_test_base[c].astype(str).map(cmap).fillna(-1).astype(np.int32)
if "uses_ai_tools_at_work" in X_base.columns:
    X_base["uses_ai_tools_at_work"] = X_base["uses_ai_tools_at_work"].astype(np.int8)
    X_test_base["uses_ai_tools_at_work"] = X_test_base["uses_ai_tools_at_work"].astype(np.int8)
for c in float_cols:
    X_base[f"{c}_floor"] = np.floor(train[c].values).astype(int)
    X_test_base[f"{c}_floor"] = np.floor(test[c].values).astype(int)

exact_int_cols = ["monthly_income", "commute_minutes", "age", "training_hours", "business_travel_days_per_year"]
for c in exact_int_cols:
    vc = pd.concat([train[c], test[c]]).value_counts()
    X_base[f"{c}_freq"] = train[c].map(vc).values
    X_test_base[f"{c}_freq"] = test[c].map(vc).values

for c in ["monthly_income", "commute_minutes", "job_role", "burnout_score", "work_mode"]:
    if c in orig.columns:
        s_o = pd.DataFrame({"k": orig[c].values, "y": y_orig}).groupby("k")["y"].agg(["count", "sum"])
        m_o = (s_o["sum"] + 5.0 * y_orig.mean()) / (s_o["count"] + 5.0)
        X_base[f"{c}_orig_te"] = train[c].map(m_o).fillna(y_orig.mean()).values
        X_test_base[f"{c}_orig_te"] = test[c].map(m_o).fillna(y_orig.mean()).values
        vc_o = orig[c].value_counts()
        X_base[f"{c}_orig_freq"] = train[c].map(vc_o).fillna(0).values
        X_test_base[f"{c}_orig_freq"] = test[c].map(vc_o).fillna(0).values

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
    group_specs.append((f"{c}_te", train[c].values, test[c].values, 15.0))
for c1, c2 in pairs_2way:
    k_tr = (X_base[c1].astype(str) + "_" + X_base[c2].astype(str)).values
    k_te = (X_test_base[c1].astype(str) + "_" + X_test_base[c2].astype(str)).values
    group_specs.append((f"te2_{c1}_{c2}", k_tr, k_te, 20.0))
for c1, c2, c3 in triples_3way:
    k_tr = (X_base[c1].astype(str) + "_" + X_base[c2].astype(str) + "_" + X_base[c3].astype(str)).values
    k_te = (X_test_base[c1].astype(str) + "_" + X_test_base[c2].astype(str) + "_" + X_test_base[c3].astype(str)).values
    group_specs.append((f"te3_{c1}_{c2}_{c3}", k_tr, k_te, 30.0))

oof_preds = np.zeros(len(train))
test_preds = np.zeros(len(test))
t0 = time.time()

for fold in range(5):
    tr_idx = folds != fold
    va_idx = folds == fold
    other_folds = [f for f in range(5) if f != fold]
    gmean = y[tr_idx].mean()

    X_tr = X_base.iloc[tr_idx].copy()
    X_va = X_base.iloc[va_idx].copy()
    X_te = X_test_base.copy()

    tr_folds = folds[tr_idx]
    y_tr = y[tr_idx]
    for col_name, k_all, k_test, smooth in group_specs:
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

    X_comb = pd.concat([X_tr, X_te], axis=0, ignore_index=True)
    y_comb = np.concatenate([y_tr, p_test_pl])
    w = np.concatenate([np.ones(len(y_tr)), np.full(len(p_test_pl), 0.50)])

    dtr = xgb.DMatrix(X_comb, label=y_comb, weight=w)
    dva = xgb.DMatrix(X_va, label=y[va_idx])
    dte = xgb.DMatrix(X_te)

    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "learning_rate": 0.02,
        "max_depth": 4,
        "min_child_weight": 100,
        "subsample": 0.8,
        "colsample_bytree": 0.50,
        "reg_alpha": 5.0,
        "reg_lambda": 30.0,
        "tree_method": "hist",
        "device": "cuda",
        "seed": 142 + fold,
    }
    bst = xgb.train(
        params, dtr, num_boost_round=6000,
        evals=[(dva, "val")], early_stopping_rounds=150, verbose_eval=False
    )
    p_va = bst.predict(dva)
    oof_preds[va_idx] = p_va
    test_preds += bst.predict(dte) / 5.0
    print(f"Fold {fold} | best_iter={bst.best_iteration:4d} | AUC={roc_auc_score(y[va_idx], p_va):.6f} | elapsed={time.time()-t0:.1f}s")

full_auc = roc_auc_score(y, oof_preds)
print(f"\n[xgb_f3_d4_pl_gpu] Full 5-Fold OOF AUC: {full_auc:.6f}")
np.save(ROOT / "oof" / "xgb_f3_d4_pl_gpu_oof.npy", oof_preds)
np.save(ROOT / "oof" / "xgb_f3_d4_pl_gpu_test.npy", test_preds)
