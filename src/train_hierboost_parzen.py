import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from scipy.special import logit, expit
import xgboost as xgb
from catboost import CatBoostClassifier, Pool

t0 = time.time()
ROOT = Path(".")
train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
orig = pd.read_csv(ROOT / "data" / "orig" / "employee_attrition_hr_2026.csv")

y = (train["attrition"] == "Yes").astype(np.float64).values
y_orig = (orig["attrition"] == "Yes").astype(np.float64).values
folds = np.load(ROOT / "oof" / "folds_5skf.npy")

feat_cols = [c for c in train.columns if c not in ["id", "attrition"]]
num_cols = [c for c in train.select_dtypes(include=[np.number]).columns if c != "id"]
cat_cols = [c for c in train.select_dtypes(exclude=[np.number]).columns if c != "attrition"]
float_cols = [c for c in num_cols if train[c].dtype == float]

print("[1/4] Computing Multi-Scale Orig-5k Parzen-RBF Kernel Features on GPU...", flush=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
scaler = StandardScaler()
ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

X_num_orig = scaler.fit_transform(orig[num_cols].values.astype(np.float32))
X_num_tr = scaler.transform(train[num_cols].values.astype(np.float32))
X_num_te = scaler.transform(test[num_cols].values.astype(np.float32))

X_cat_orig = ohe.fit_transform(orig[cat_cols].astype(str)).astype(np.float32) * 0.5
X_cat_tr = ohe.transform(train[cat_cols].astype(str)).astype(np.float32) * 0.5
X_cat_te = ohe.transform(test[cat_cols].astype(str)).astype(np.float32) * 0.5

Z_orig = torch.tensor(np.hstack([X_num_orig, X_cat_orig]), device=device, dtype=torch.float32)
Z_tr = np.hstack([X_num_tr, X_cat_tr])
Z_te = np.hstack([X_num_te, X_cat_te])
y_orig_t = torch.tensor(y_orig, device=device, dtype=torch.float32)
orig_norm2 = (Z_orig ** 2).sum(dim=1)
d_dim = Z_orig.shape[1]
orig_mean = float(y_orig.mean())

def compute_parzen(Z_np: np.ndarray, bandwidths=(0.35, 0.70, 1.40), chunk_size=8192):
    out_probs = {h: np.zeros(len(Z_np), dtype=np.float32) for h in bandwidths}
    out_dens = {h: np.zeros(len(Z_np), dtype=np.float32) for h in bandwidths}
    for i in range(0, len(Z_np), chunk_size):
        xb = torch.tensor(Z_np[i:i+chunk_size], device=device, dtype=torch.float32)
        dist2 = ((xb ** 2).sum(dim=1, keepdim=True) + orig_norm2.unsqueeze(0) - 2.0 * (xb @ Z_orig.T)).clamp(min=0.0)
        dist2_scaled = dist2 / float(d_dim)
        for h in bandwidths:
            K = torch.exp(-dist2_scaled / (2.0 * h * h))
            w_sum = K.sum(dim=1)
            y_sum = K @ y_orig_t
            p = (y_sum + 2.0 * orig_mean) / (w_sum + 2.0)
            out_probs[h][i:i+chunk_size] = logit(np.clip(p.cpu().numpy(), 1e-5, 1 - 1e-5))
            out_dens[h][i:i+chunk_size] = torch.log(w_sum + 1e-8).cpu().numpy()
    return out_probs, out_dens

tr_p, tr_d = compute_parzen(Z_tr)
te_p, te_d = compute_parzen(Z_te)
print(f"  Parzen-RBF done in {time.time()-t0:.1f}s | h=0.70 AUC={roc_auc_score(y, expit(tr_p[0.70])):.6f}", flush=True)

# Build base dataframe with raw + floor + Parzen-RBF
X_base = train[feat_cols].copy()
X_test_base = test[feat_cols].copy()
for c in float_cols:
    X_base[f"{c}_floor"] = np.floor(train[c].values).astype(int)
    X_test_base[f"{c}_floor"] = np.floor(test[c].values).astype(int)

for h in (0.35, 0.70, 1.40):
    X_base[f"parzen_llr_{h}"] = tr_p[h]
    X_base[f"parzen_dens_{h}"] = tr_d[h]
    X_test_base[f"parzen_llr_{h}"] = te_p[h]
    X_test_base[f"parzen_dens_{h}"] = te_d[h]

exact_int_cols = ["monthly_income", "commute_minutes", "age", "training_hours", "business_travel_days_per_year"]
for c in exact_int_cols:
    vc = pd.concat([train[c], test[c]]).value_counts()
    X_base[f"{c}_freq"] = np.log1p(train[c].map(vc).values).astype(np.float32)
    X_test_base[f"{c}_freq"] = np.log1p(test[c].map(vc).values).astype(np.float32)

# Hierarchical Lookup Specs (Level 1 -> Level 2 -> Level 3)
l1_cols = cat_cols + [f"{c}_floor" for c in float_cols] + exact_int_cols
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

def shrunk_hal_encode(keys_tr, y_tr, prior_logit_tr, keys_va, prior_logit_va, keys_te, prior_logit_te, smooth=20.0):
    """Shrink group target rate toward parent prior probability instead of global mean."""
    prior_p = expit(prior_logit_tr)
    df = pd.DataFrame({"k": keys_tr, "y": y_tr, "p0": prior_p})
    g = df.groupby("k").agg(cnt=("y", "count"), y_sum=("y", "sum"), p0_mean=("p0", "mean"))
    post_p = (g["y_sum"] + smooth * g["p0_mean"]) / (g["cnt"] + smooth)
    delta = logit(np.clip(post_p.values, 1e-5, 1 - 1e-5)) - logit(np.clip(g["p0_mean"].values, 1e-5, 1 - 1e-5))
    mp = pd.Series(delta, index=g.index)
    va_delta = pd.Series(keys_va).map(mp).fillna(0.0).values
    te_delta = pd.Series(keys_te).map(mp).fillna(0.0).values
    return prior_logit_va + va_delta, prior_logit_te + te_delta

print("[2/4] Training 5-Fold HierGLM + HierBoost (XGB3 & Cat4)...", flush=True)
hierglm_oof = np.zeros(len(train), dtype=np.float64)
hierglm_test = np.zeros(len(test), dtype=np.float64)
xgb_oof = np.zeros(len(train), dtype=np.float64)
xgb_test = np.zeros(len(test), dtype=np.float64)
cat_oof = np.zeros(len(train), dtype=np.float64)
cat_test = np.zeros(len(test), dtype=np.float64)

for c in cat_cols:
    cats = sorted(pd.concat([X_base[c], X_test_base[c]]).astype(str).unique())
    dtype = pd.CategoricalDtype(categories=cats)
    X_base[c] = X_base[c].astype(str).astype(dtype)
    X_test_base[c] = X_test_base[c].astype(str).astype(dtype)

for fold in range(5):
    ft = time.time()
    tr_idx = folds != fold
    va_idx = folds == fold
    other_folds = [f for f in range(5) if f != fold]
    tr_folds = folds[tr_idx]
    y_tr = y[tr_idx]
    g_logit = logit(np.clip(y_tr.mean(), 1e-5, 1 - 1e-5))

    X_tr = X_base.iloc[tr_idx].copy()
    X_va = X_base.iloc[va_idx].copy()
    X_te = X_test_base.copy()

    # Level 1 HAL (shrunk toward global mean)
    hal_cols = []
    for c in l1_cols:
        k_all = X_base[c].astype(str).values
        k_test = X_test_base[c].astype(str).values
        k_tr_all = k_all[tr_idx]
        tr_col = np.zeros(tr_idx.sum(), dtype=np.float32)
        p0_tr = np.full(tr_idx.sum(), g_logit, dtype=np.float64)
        for inf in other_folds:
            itr, iva = tr_folds != inf, tr_folds == inf
            m_inf = logit(np.clip(y_tr[itr].mean(), 1e-5, 1 - 1e-5))
            va_d, _ = shrunk_hal_encode(
                k_tr_all[itr], y_tr[itr], np.full(itr.sum(), m_inf),
                k_tr_all[iva], np.full(iva.sum(), m_inf),
                k_test, np.full(len(k_test), m_inf), smooth=15.0
            )
            tr_col[iva] = va_d
        va_d, te_d = shrunk_hal_encode(
            k_tr_all, y_tr, p0_tr,
            k_all[va_idx], np.full(va_idx.sum(), g_logit),
            k_test, np.full(len(k_test), g_logit), smooth=15.0
        )
        col = f"hal1_{c}"
        X_tr[col] = tr_col
        X_va[col] = va_d.astype(np.float32)
        X_te[col] = te_d.astype(np.float32)
        hal_cols.append(col)

    # Level 2 HAL (shrunk toward parent Level-1 average log-odds)
    for c1, c2 in pairs_2way:
        k_all = (X_base[c1].astype(str) + "_" + X_base[c2].astype(str)).values
        k_test = (X_test_base[c1].astype(str) + "_" + X_test_base[c2].astype(str)).values
        k_tr_all = k_all[tr_idx]
        p0_tr = 0.5 * (X_tr[f"hal1_{c1}"].values + X_tr[f"hal1_{c2}"].values)
        p0_va = 0.5 * (X_va[f"hal1_{c1}"].values + X_va[f"hal1_{c2}"].values)
        p0_te = 0.5 * (X_te[f"hal1_{c1}"].values + X_te[f"hal1_{c2}"].values)
        tr_col = np.zeros(tr_idx.sum(), dtype=np.float32)
        for inf in other_folds:
            itr, iva = tr_folds != inf, tr_folds == inf
            va_d, _ = shrunk_hal_encode(
                k_tr_all[itr], y_tr[itr], p0_tr[itr],
                k_tr_all[iva], p0_tr[iva], k_test, p0_te, smooth=25.0
            )
            tr_col[iva] = va_d
        va_d, te_d = shrunk_hal_encode(k_tr_all, y_tr, p0_tr, k_all[va_idx], p0_va, k_test, p0_te, smooth=25.0)
        col = f"hal2_{c1}_{c2}"
        X_tr[col] = tr_col
        X_va[col] = va_d.astype(np.float32)
        X_te[col] = te_d.astype(np.float32)
        hal_cols.append(col)

    # Level 3 HAL (shrunk toward parent Level-2 log-odds)
    for c1, c2, c3 in triples_3way:
        k_all = (X_base[c1].astype(str) + "_" + X_base[c2].astype(str) + "_" + X_base[c3].astype(str)).values
        k_test = (X_test_base[c1].astype(str) + "_" + X_test_base[c2].astype(str) + "_" + X_test_base[c3].astype(str)).values
        k_tr_all = k_all[tr_idx]
        parent_col = next(
            (pc for pc in [f"hal2_{c1}_{c2}", f"hal2_{c1}_{c3}", f"hal2_{c2}_{c3}"] if pc in X_tr.columns),
            None
        )
        if parent_col is not None:
            p0_tr, p0_va, p0_te = X_tr[parent_col].values, X_va[parent_col].values, X_te[parent_col].values
        else:
            p0_tr = (X_tr[f"hal1_{c1}"].values + X_tr[f"hal1_{c2}"].values + X_tr[f"hal1_{c3}"].values) / 3.0
            p0_va = (X_va[f"hal1_{c1}"].values + X_va[f"hal1_{c2}"].values + X_va[f"hal1_{c3}"].values) / 3.0
            p0_te = (X_te[f"hal1_{c1}"].values + X_te[f"hal1_{c2}"].values + X_te[f"hal1_{c3}"].values) / 3.0
        tr_col = np.zeros(tr_idx.sum(), dtype=np.float32)
        for inf in other_folds:
            itr, iva = tr_folds != inf, tr_folds == inf
            va_d, _ = shrunk_hal_encode(
                k_tr_all[itr], y_tr[itr], p0_tr[itr],
                k_tr_all[iva], p0_tr[iva], k_test, p0_te, smooth=35.0
            )
            tr_col[iva] = va_d
        va_d, te_d = shrunk_hal_encode(k_tr_all, y_tr, p0_tr, k_all[va_idx], p0_va, k_test, p0_te, smooth=35.0)
        col = f"hal3_{c1}_{c2}_{c3}"
        X_tr[col] = tr_col
        X_va[col] = va_d.astype(np.float32)
        X_te[col] = te_d.astype(np.float32)
        hal_cols.append(col)

    # HierGLM on HAL + Parzen-RBF
    glm_cols = hal_cols + [f"parzen_llr_{h}" for h in (0.35, 0.70, 1.40)] + [f"parzen_dens_{h}" for h in (0.35, 0.70, 1.40)]
    glm_sc = StandardScaler()
    G_tr = glm_sc.fit_transform(X_tr[glm_cols].values)
    G_va = glm_sc.transform(X_va[glm_cols].values)
    G_te = glm_sc.transform(X_te[glm_cols].values)
    glm = LogisticRegression(C=0.05, max_iter=500).fit(G_tr, y_tr)
    m_tr = logit(np.clip(glm.predict_proba(G_tr)[:, 1], 1e-5, 1 - 1e-5))
    m_va = logit(np.clip(glm.predict_proba(G_va)[:, 1], 1e-5, 1 - 1e-5))
    m_te = logit(np.clip(glm.predict_proba(G_te)[:, 1], 1e-5, 1 - 1e-5))
    hierglm_oof[va_idx] = expit(m_va)
    hierglm_test += expit(m_te) / 5.0

    # XGBoost CUDA depth=3 using HierGLM as base_margin
    X_tr_x, X_va_x, X_te_x = X_tr.copy(), X_va.copy(), X_te.copy()
    for c in cat_cols:
        X_tr_x[c] = X_tr_x[c].cat.codes.astype(np.int32)
        X_va_x[c] = X_va_x[c].cat.codes.astype(np.int32)
        X_te_x[c] = X_te_x[c].cat.codes.astype(np.int32)
    ftypes = ["c" if c in cat_cols else "q" for c in X_tr_x.columns]
    dtr = xgb.DMatrix(X_tr_x.values.astype(np.float32), label=y_tr, base_margin=m_tr, feature_types=ftypes, enable_categorical=True)
    dva = xgb.DMatrix(X_va_x.values.astype(np.float32), label=y[va_idx], base_margin=m_va, feature_types=ftypes, enable_categorical=True)
    dte = xgb.DMatrix(X_te_x.values.astype(np.float32), base_margin=m_te, feature_types=ftypes, enable_categorical=True)
    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "device": "cuda",
        "max_depth": 3,
        "learning_rate": 0.02,
        "subsample": 0.8,
        "colsample_bytree": 0.45,
        "min_child_weight": 300,
        "reg_alpha": 20.0,
        "reg_lambda": 50.0,
        "max_bin": 1024,
        "seed": 42 + fold,
    }
    mx = xgb.train(xgb_params, dtr, num_boost_round=4000, evals=[(dva, "va")], early_stopping_rounds=120, verbose_eval=False)
    p_va_x = mx.predict(dva)
    xgb_oof[va_idx] = p_va_x
    xgb_test += mx.predict(dte) / 5.0

    # CatBoost GPU depth=4 on all features + hierglm_margin
    X_tr_c, X_va_c, X_te_c = X_tr.copy(), X_va.copy(), X_te.copy()
    X_tr_c["hierglm_margin"] = m_tr
    X_va_c["hierglm_margin"] = m_va
    X_te_c["hierglm_margin"] = m_te
    for c in cat_cols:
        X_tr_c[c] = X_tr_c[c].astype(str)
        X_va_c[c] = X_va_c[c].astype(str)
        X_te_c[c] = X_te_c[c].astype(str)
    cb = CatBoostClassifier(
        iterations=4000, learning_rate=0.03, depth=4, l2_leaf_reg=60.0,
        eval_metric="AUC", task_type="GPU", random_seed=42 + fold, verbose=0
    )
    cb.fit(X_tr_c, y_tr, cat_features=cat_cols, eval_set=(X_va_c, y[va_idx]), early_stopping_rounds=150, verbose=False)
    p_va_c = cb.predict_proba(X_va_c)[:, 1]
    cat_oof[va_idx] = p_va_c
    cat_test += cb.predict_proba(X_te_c)[:, 1] / 5.0

    print(
        f"Fold {fold} | HierGLM={roc_auc_score(y[va_idx], hierglm_oof[va_idx]):.6f} | "
        f"HierXGB3={roc_auc_score(y[va_idx], p_va_x):.6f} | "
        f"HierCat4={roc_auc_score(y[va_idx], p_va_c):.6f} | {time.time()-ft:.1f}s",
        flush=True
    )

for stem, oof_arr, te_arr in [
    ("hierglm_parzen", hierglm_oof, hierglm_test),
    ("hierboost_xgb3", xgb_oof, xgb_test),
    ("hierboost_cat4", cat_oof, cat_test),
]:
    auc = roc_auc_score(y, oof_arr)
    print(f"[{stem}] 5-Fold OOF AUC: {auc:.6f}", flush=True)
    np.save(ROOT / "oof" / f"{stem}_oof.npy", oof_arr)
    np.save(ROOT / "oof" / f"{stem}_test.npy", te_arr)
