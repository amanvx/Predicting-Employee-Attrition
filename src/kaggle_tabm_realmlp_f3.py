# ============================================================
# Kaggle GPU T4 x2 Notebook: TabM + RealMLP with F3 Features
# (Exact Int TE/Freq + 10 2-way Floor TEs + 4 3-way Floor TEs)
# ============================================================
# Run in Kaggle Notebook with Accelerator = GPU T4 x2, Internet = ON
# Cell 1: !pip install -q pytabkit

import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from scipy.special import logit, expit
from pytabkit import TabM_D_Classifier, RealMLP_TD_Classifier

t_start = time.time()
print("[STEP 1/4] Detecting data & GPUs...", flush=True)
n_gpus = torch.cuda.device_count()
print(f"[STEP 1/4] GPUs detected: {n_gpus} -> {[torch.cuda.get_device_name(i) for i in range(n_gpus)]}", flush=True)

# Auto-detect competition data path
candidates = [
    Path("/kaggle/input/competitions/playground-series-s6e12"),
    Path("/kaggle/input/playground-series-s6e12"),
]
DATA_DIR = next((p for p in candidates if (p / "train.csv").exists()), None)
assert DATA_DIR is not None, "Attach playground-series-s6e12 competition data!"

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
y = (train["attrition"] == "Yes").astype(np.int64).values
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = np.zeros(len(train), dtype=np.int64)
for f, (_, va) in enumerate(skf.split(train, y)):
    folds[va] = f

num_cols = [c for c in train.select_dtypes(include=[np.number]).columns if c != "id"]
cat_cols = [c for c in train.select_dtypes(exclude=[np.number]).columns if c != "attrition"]
float_cols = [c for c in num_cols if train[c].dtype == float]

X_base = train.drop(columns=["id", "attrition"]).copy()
X_test_base = test.drop(columns=["id"]).copy()

# Staircase floor features
for c in float_cols:
    X_base[f"{c}_floor"] = np.floor(train[c].values).astype(int)
    X_test_base[f"{c}_floor"] = np.floor(test[c].values).astype(int)

# Exact Integer Frequency Encoding (train + test)
exact_int_cols = ["monthly_income", "commute_minutes", "age", "training_hours", "business_travel_days_per_year"]
for c in exact_int_cols:
    vc = pd.concat([train[c], test[c]]).value_counts()
    X_base[f"{c}_freq"] = np.log1p(train[c].map(vc).values)
    X_test_base[f"{c}_freq"] = np.log1p(test[c].map(vc).values)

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

# Convert categoricals to string for pytabkit
all_cat_cols = cat_cols + [f"{c}_floor" for c in float_cols]
for c in all_cat_cols:
    X_base[c] = X_base[c].astype(str)
    X_test_base[c] = X_test_base[c].astype(str)

print(f"[STEP 1/4 DONE] Base shape={X_base.shape}, TE specs={len(group_specs)} ({time.time()-t_start:.1f}s)", flush=True)

def build_fold_data(fold):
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
        X_tr[col_name] = tr_te.astype(np.float32)
        X_va[col_name] = pd.Series(k_all[va_idx]).map(mp_full).fillna(gmean).values.astype(np.float32)
        X_te[col_name] = pd.Series(k_test).map(mp_full).fillna(gmean).values.astype(np.float32)
    return X_tr, y_tr, X_va, y[va_idx], X_te, va_idx

print("[STEP 2/4] Training 5-Fold TabM_D_Classifier (F3 features) on GPU:0...", flush=True)
oof_tabm = np.zeros(len(train), dtype=np.float64)
test_tabm = np.zeros(len(test), dtype=np.float64)

for fold in range(5):
    ft = time.time()
    X_tr, y_tr, X_va, y_va, X_te, va_idx = build_fold_data(fold)
    model = TabM_D_Classifier(
        device="cuda:0",
        random_state=42 + fold,
        n_epochs=25,
        batch_size=2048,
        patience=5,
        verbosity=0,
    )
    model.fit(X_tr, y_tr, X_va, y_va, cat_col_names=all_cat_cols)
    p_va = model.predict_proba(X_va)[:, 1]
    oof_tabm[va_idx] = p_va
    test_tabm += model.predict_proba(X_te)[:, 1] / 5.0
    print(f"  -> [TabM_F3] Fold {fold+1}/5 DONE | AUC={roc_auc_score(y_va, p_va):.6f} | {time.time()-ft:.1f}s", flush=True)

tabm_auc = roc_auc_score(y, oof_tabm)
print(f"[STEP 2/4 DONE] TabM_F3 5-Fold OOF AUC={tabm_auc:.6f}", flush=True)
np.save("tabm_f3_oof.npy", oof_tabm)
np.save("tabm_f3_test.npy", test_tabm)

print("[STEP 3/4] Training 5-Fold RealMLP_TD_Classifier (F3 features) on GPU:0...", flush=True)
oof_rmlp = np.zeros(len(train), dtype=np.float64)
test_rmlp = np.zeros(len(test), dtype=np.float64)

for fold in range(5):
    ft = time.time()
    X_tr, y_tr, X_va, y_va, X_te, va_idx = build_fold_data(fold)
    model = RealMLP_TD_Classifier(
        device="cuda:0",
        random_state=142 + fold,
        n_epochs=25,
        batch_size=2048,
        verbosity=0,
    )
    model.fit(X_tr, y_tr, X_va, y_va, cat_col_names=all_cat_cols)
    p_va = model.predict_proba(X_va)[:, 1]
    oof_rmlp[va_idx] = p_va
    test_rmlp += model.predict_proba(X_te)[:, 1] / 5.0
    print(f"  -> [RealMLP_F3] Fold {fold+1}/5 DONE | AUC={roc_auc_score(y_va, p_va):.6f} | {time.time()-ft:.1f}s", flush=True)

rmlp_auc = roc_auc_score(y, oof_rmlp)
print(f"[STEP 3/4 DONE] RealMLP_F3 5-Fold OOF AUC={rmlp_auc:.6f}", flush=True)
np.save("realmlp_f3_oof.npy", oof_rmlp)
np.save("realmlp_f3_test.npy", test_rmlp)

print("[STEP 4/4] Blending & saving outputs...", flush=True)
eps = 1e-6
b_oof = expit(0.60 * logit(np.clip(oof_tabm, eps, 1 - eps)) + 0.40 * logit(np.clip(oof_rmlp, eps, 1 - eps)))
b_test = expit(0.60 * logit(np.clip(test_tabm, eps, 1 - eps)) + 0.40 * logit(np.clip(test_rmlp, eps, 1 - eps)))
print(f"[ALL DONE] TabM+RealMLP F3 Blend OOF AUC={roc_auc_score(y, b_oof):.6f} | Total: {time.time()-t_start:.1f}s", flush=True)
pd.DataFrame({"id": test["id"], "attrition": b_test}).to_csv("sub_tabm_rmlp_f3.csv", index=False)
