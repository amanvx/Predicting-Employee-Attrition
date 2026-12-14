import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

ROOT = Path(".")
train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
orig = pd.read_csv(ROOT / "data" / "orig" / "employee_attrition_hr_2026.csv")

y = (train["attrition"] == "Yes").astype(np.float64).values
y_orig = (orig["attrition"] == "Yes").astype(np.float64).values
folds = np.load(ROOT / "oof" / "folds_5skf.npy")

num_cols = [c for c in train.select_dtypes(include=[np.number]).columns if c != "id"]
cat_cols = [c for c in train.select_dtypes(exclude=[np.number]).columns if c != "attrition"]
float_cols = [c for c in num_cols if train[c].dtype == float]

X = train.drop(columns=["id", "attrition"]).copy()
for c in cat_cols:
    X[c] = X[c].astype("category")
for c in float_cols:
    X[f"{c}_floor"] = np.floor(train[c].values).astype(int)

tr_idx = folds != 0
va_idx = folds == 0
global_mean = y[tr_idx].mean()

def add_te_and_freq(df_feat, cols, smooth=15.0, add_freq=True):
    out = df_feat.copy()
    for c in cols:
        vals = train[c].values
        te_feat = np.zeros(len(train))
        for f in [1, 2, 3, 4]:
            itr = (folds != 0) & (folds != f)
            iva = folds == f
            s = pd.DataFrame({"k": vals[itr], "y": y[itr]}).groupby("k")["y"].agg(["count", "sum"])
            m = (s["sum"] + smooth * y[itr].mean()) / (s["count"] + smooth)
            te_feat[iva] = pd.Series(vals[iva]).map(m).fillna(y[itr].mean()).values
        s = pd.DataFrame({"k": vals[tr_idx], "y": y[tr_idx]}).groupby("k")["y"].agg(["count", "sum"])
        m = (s["sum"] + smooth * global_mean) / (s["count"] + smooth)
        te_feat[va_idx] = pd.Series(vals[va_idx]).map(m).fillna(global_mean).values
        out[f"{c}_te"] = te_feat
        if add_freq:
            vc = pd.concat([train[c], test[c]]).value_counts()
            out[f"{c}_freq"] = train[c].map(vc).values
    return out

def add_group_te(df_feat, tuples, smooth=20.0, prefix="te"):
    out = df_feat.copy()
    for cols in tuples:
        k_tr = out[cols[0]].astype(str)
        for c in cols[1:]:
            k_tr = k_tr + "_" + out[c].astype(str)
        te_feat = np.zeros(len(train))
        for f in [1, 2, 3, 4]:
            itr = (folds != 0) & (folds != f)
            iva = folds == f
            s = pd.DataFrame({"k": k_tr.values[itr], "y": y[itr]}).groupby("k")["y"].agg(["count", "sum"])
            m = (s["sum"] + smooth * y[itr].mean()) / (s["count"] + smooth)
            te_feat[iva] = pd.Series(k_tr.values[iva]).map(m).fillna(y[itr].mean()).values
        s = pd.DataFrame({"k": k_tr.values[tr_idx], "y": y[tr_idx]}).groupby("k")["y"].agg(["count", "sum"])
        m = (s["sum"] + smooth * global_mean) / (s["count"] + smooth)
        te_feat[va_idx] = pd.Series(k_tr.values[va_idx]).map(m).fillna(global_mean).values
        out[f"{prefix}_{'_'.join(cols)}"] = te_feat
    return out

# Build F3 baseline
X_3 = add_te_and_freq(X, ["monthly_income", "commute_minutes", "age", "training_hours", "business_travel_days_per_year"], smooth=15.0)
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
X_3 = add_group_te(X_3, pairs_2way, smooth=20.0, prefix="te2")
for c in ["monthly_income", "commute_minutes", "job_role", "burnout_score", "work_mode"]:
    if c in orig.columns:
        s_o = pd.DataFrame({"k": orig[c].values, "y": y_orig}).groupby("k")["y"].agg(["count", "sum"])
        m_o = (s_o["sum"] + 5.0 * y_orig.mean()) / (s_o["count"] + 5.0)
        X_3[f"{c}_orig_te"] = train[c].map(m_o).fillna(y_orig.mean()).values
        vc_o = orig[c].value_counts()
        X_3[f"{c}_orig_freq"] = train[c].map(vc_o).fillna(0).values
triples_3way = [
    ("burnout_score_floor", "engagement_score_floor", "work_mode"),
    ("burnout_score_floor", "work_life_balance_score_floor", "work_mode"),
    ("engagement_score_floor", "manager_support_score_floor", "work_mode"),
    ("burnout_score_floor", "overtime_hours_per_week_floor", "work_mode"),
]
X_3 = add_group_te(X_3, triples_3way, smooth=30.0, prefix="te3")

# F4: Add performance_rating & commute_minutes_floor 2-way/3-way TEs
extra_2way = [
    ("performance_rating", "burnout_score_floor"),
    ("performance_rating", "engagement_score_floor"),
    ("performance_rating", "work_mode"),
    ("performance_rating", "salary_hike_pct_floor"),
    ("commute_minutes", "burnout_score_floor"),
]
extra_3way = [
    ("performance_rating", "burnout_score_floor", "work_mode"),
    ("performance_rating", "engagement_score_floor", "work_mode"),
    ("burnout_score_floor", "engagement_score_floor", "salary_hike_pct_floor"),
    ("burnout_score_floor", "work_life_balance_score_floor", "overtime_hours_per_week_floor"),
]
X_4 = add_group_te(X_3, extra_2way, smooth=20.0, prefix="te2")
X_4 = add_group_te(X_4, extra_3way, smooth=30.0, prefix="te3")

params = dict(
    n_estimators=1500, learning_rate=0.04, num_leaves=15, min_child_samples=100,
    subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=-1, verbose=-1
)
m4 = lgb.LGBMClassifier(**params)
m4.fit(X_4.iloc[tr_idx], y[tr_idx], eval_set=[(X_4.iloc[va_idx], y[va_idx])], callbacks=[lgb.early_stopping(50, verbose=False)])
p4 = m4.predict_proba(X_4.iloc[va_idx])[:, 1]
print(f"F4 (+ perf_rating & extra 2/3-way TEs): {roc_auc_score(y[va_idx], p4):.6f} (iter={m4.best_iteration_})")
