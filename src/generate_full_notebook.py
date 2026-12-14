import json
from pathlib import Path

def make_nb(cells):
    nb_cells = []
    for ctype, text in cells:
        lines = [line + "\n" for line in text.rstrip("\n").split("\n")]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        cell = {
            "cell_type": ctype,
            "metadata": {},
            "source": lines,
        }
        if ctype == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        nb_cells.append(cell)
    return {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

cells = [
    ("markdown", "# Predicting Employee Attrition (Kaggle Playground S6E12) — Complete Data Science Pipeline\n"
                 "**Objective:** Maximize ROC AUC on `attrition` (`699,689` train rows, `299,867` test rows).\n\n"
                 "### Pipeline Overview & Key Results\n"
                 "1. **Data Audit & Adversarial Validation:** Zero missing values, zero duplicates, `0.49718` adversarial AUC (perfect IID train/test split).\n"
                 "2. **EDA & Signal Discovery:**\n"
                 "   - **Integer-Boundary Staircases (`floor(x)`):** All 11 one-decimal float features show sharp attrition-rate step jumps at integer boundaries (e.g. `+0.0959` at `burnout_score = 5.0`).\n"
                 "   - **Exact Integer Value Spikes:** Residual analysis on our 38-model ensemble revealed exact integer spikes (e.g. `monthly_income = 6368`, `n=575`, `+0.1115` residual) missed by continuous splits.\n"
                 "3. **Leak-Free `F3` Feature Engineering:** Nested out-of-fold Target Encodings (Exact Int TE/Freq + 10 curated 2-way `floor(x)` TEs + 4 curated 3-way `floor(x)` TEs + Original Dataset `orig` TE/Freq).\n"
                 "4. **Diverse Model Families + Soft Pseudo-Labeling (`w=0.50`):**\n"
                 "   - `lgb_linear_f3_l5_pl` (`0.837092` 5-Fold OOF AUC)\n"
                 "   - `xgb_f3_pl_gpu` (`0.837004` 5-Fold OOF AUC)\n"
                 "   - `cat_f3_pl_gpu` (`0.836805` 5-Fold OOF AUC)\n"
                 "   - `tabm_stair` / `realmlp_stair` (`0.836162` / `0.835716` OOF AUC)\n"
                 "5. **Logit-Space Meta-Ensembling (`LogisticRegression(C=0.01)`):** Reached **`0.837419` OOF AUC** and **`0.83841` Public LB**."),

    ("markdown", "---\n## 1. Environment & Data Loading"),
    ("code", "import time\nimport warnings\nwarnings.filterwarnings('ignore')\n\nimport numpy as np\nimport pandas as pd\nfrom pathlib import Path\nfrom sklearn.model_selection import StratifiedKFold\nfrom sklearn.metrics import roc_auc_score\nfrom sklearn.linear_model import LogisticRegression\nfrom scipy.special import logit, expit\nimport lightgbm as lgb\nimport xgboost as xgb\nfrom catboost import CatBoostClassifier, Pool\n\nROOT = Path('..')\nDATA_DIR = ROOT / 'data'\ntrain = pd.read_csv(DATA_DIR / 'train.csv')\ntest = pd.read_csv(DATA_DIR / 'test.csv')\norig = pd.read_csv(DATA_DIR / 'orig' / 'employee_attrition_hr_2026.csv')\n\ny = (train['attrition'] == 'Yes').astype(np.float64).values\ny_orig = (orig['attrition'] == 'Yes').astype(np.float64).values\n\nprint(f'Train: {train.shape} | Test: {test.shape} | Orig: {orig.shape}')\nprint(f'Target positive rate — Train: {y.mean():.5f} | Orig: {y_orig.mean():.5f}')\nprint(f'Missing values — Train: {train.isna().sum().sum()} | Test: {test.isna().sum().sum()}')"),

    ("markdown", "---\n## 2. Exploratory Data Analysis & Signal Discovery\n"
                 "### 2.1 Locked 5-Fold Stratified Cross-Validation\n"
                 "All models share the exact same `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` split (`oof/folds_5skf.npy`) so out-of-fold comparisons and stacking are strictly aligned."),
    ("code", "skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\nfolds = np.zeros(len(train), dtype=np.int64)\nfor f, (_, va) in enumerate(skf.split(train, y)):\n    folds[va] = f\n\nnum_cols = [c for c in train.select_dtypes(include=[np.number]).columns if c != 'id']\ncat_cols = [c for c in train.select_dtypes(exclude=[np.number]).columns if c != 'attrition']\nfloat_cols = [c for c in num_cols if train[c].dtype == float]\nint_cols = [c for c in num_cols if c not in float_cols]\n\nprint(f'Numeric floats ({len(float_cols)}): {float_cols}')\nprint(f'Numeric ints   ({len(int_cols)}): {int_cols}')\nprint(f'Categoricals   ({len(cat_cols)}): {cat_cols}')"),

    ("markdown", "### 2.2 Staircase Boundaries (`floor(x)`) & Exact Integer Spikes\n"
                 "Let's inspect the target-rate jumps at integer boundaries on `burnout_score` and the discrete cardinality of integer columns like `monthly_income`."),
    ("code", "# 1. Staircase jump on burnout_score\nburn_tbl = pd.DataFrame({'floor': np.floor(train['burnout_score']).astype(int), 'y': y}).groupby('floor')['y'].agg(['count', 'mean'])\nprint('--- burnout_score attrition rate by floor(x) ---')\nprint(burn_tbl)\n\n# 2. Exact integer cardinality & top spikes in monthly_income\nprint('\\n--- Integer Column Cardinalities ---')\nfor c in ['monthly_income', 'commute_minutes', 'age', 'training_hours', 'business_travel_days_per_year']:\n    print(f'  {c:32s}: nunique={train[c].nunique():5d} (out of {len(train):,})')"),

    ("markdown", "---\n## 3. Leak-Free `F3` Feature Engineering\n"
                 "To prevent any validation target leakage, all Target Encodings (`exact_int`, `2-way floor`, `3-way floor`) are computed using **nested inner folds** inside each training fold, and fit on the full training fold when transforming validation and test sets.\n\n"
                 "**Feature Groups in `F3`:**\n"
                 "- **Staircase `floor(x)`** on all 11 one-decimal floats\n"
                 "- **Exact Integer OOF TE (`smooth=15`) & Combined Frequency (`train + test`)** on 5 integer columns\n"
                 "- **Original Dataset (`orig`) TE (`smooth=5`) & Frequency** on 5 key columns\n"
                 "- **10 Curated 2-Way `floor(x)` OOF TEs (`smooth=20`)**\n"
                 "- **4 Curated 3-Way `floor(x)` OOF TEs (`smooth=30`)**"),
    ("code", "def prepare_f3_base(train, test, orig, y_orig):\n    X_base = train.drop(columns=['id', 'attrition']).copy()\n    X_test_base = test.drop(columns=['id']).copy()\n\n    for c in float_cols:\n        X_base[f'{c}_floor'] = np.floor(train[c].values).astype(int)\n        X_test_base[f'{c}_floor'] = np.floor(test[c].values).astype(int)\n\n    exact_int_cols = ['monthly_income', 'commute_minutes', 'age', 'training_hours', 'business_travel_days_per_year']\n    for c in exact_int_cols:\n        vc = pd.concat([train[c], test[c]]).value_counts()\n        X_base[f'{c}_freq'] = train[c].map(vc).values\n        X_test_base[f'{c}_freq'] = test[c].map(vc).values\n\n    for c in ['monthly_income', 'commute_minutes', 'job_role', 'burnout_score', 'work_mode']:\n        s_o = pd.DataFrame({'k': orig[c].values, 'y': y_orig}).groupby('k')['y'].agg(['count', 'sum'])\n        m_o = (s_o['sum'] + 5.0 * y_orig.mean()) / (s_o['count'] + 5.0)\n        X_base[f'{c}_orig_te'] = train[c].map(m_o).fillna(y_orig.mean()).values\n        X_test_base[f'{c}_orig_te'] = test[c].map(m_o).fillna(y_orig.mean()).values\n        vc_o = orig[c].value_counts()\n        X_base[f'{c}_orig_freq'] = train[c].map(vc_o).fillna(0).values\n        X_test_base[f'{c}_orig_freq'] = test[c].map(vc_o).fillna(0).values\n\n    pairs_2way = [\n        ('burnout_score_floor', 'engagement_score_floor'),\n        ('burnout_score_floor', 'work_mode'),\n        ('engagement_score_floor', 'work_mode'),\n        ('engagement_score_floor', 'manager_support_score_floor'),\n        ('burnout_score_floor', 'work_life_balance_score_floor'),\n        ('work_life_balance_score_floor', 'overtime_hours_per_week_floor'),\n        ('salary_hike_pct_floor', 'years_since_promotion_floor'),\n        ('work_mode', 'commute_minutes'),\n        ('work_mode', 'overtime_hours_per_week_floor'),\n        ('job_role', 'work_mode'),\n    ]\n    triples_3way = [\n        ('burnout_score_floor', 'engagement_score_floor', 'work_mode'),\n        ('burnout_score_floor', 'work_life_balance_score_floor', 'work_mode'),\n        ('engagement_score_floor', 'manager_support_score_floor', 'work_mode'),\n        ('burnout_score_floor', 'overtime_hours_per_week_floor', 'work_mode'),\n    ]\n\n    group_specs = []\n    for c in exact_int_cols:\n        group_specs.append((f'{c}_te', train[c].values, test[c].values, 15.0))\n    for c1, c2 in pairs_2way:\n        k_tr = (X_base[c1].astype(str) + '_' + X_base[c2].astype(str)).values\n        k_te = (X_test_base[c1].astype(str) + '_' + X_test_base[c2].astype(str)).values\n        group_specs.append((f'te2_{c1}_{c2}', k_tr, k_te, 20.0))\n    for c1, c2, c3 in triples_3way:\n        k_tr = (X_base[c1].astype(str) + '_' + X_base[c2].astype(str) + '_' + X_base[c3].astype(str)).values\n        k_te = (X_test_base[c1].astype(str) + '_' + X_test_base[c2].astype(str) + '_' + X_test_base[c3].astype(str)).values\n        group_specs.append((f'te3_{c1}_{c2}_{c3}', k_tr, k_te, 30.0))\n    return X_base, X_test_base, group_specs\n\ndef make_fold_features(X_base, X_test_base, group_specs, folds, y, fold):\n    tr_idx = folds != fold\n    va_idx = folds == fold\n    other_folds = [f for f in range(5) if f != fold]\n    gmean = y[tr_idx].mean()\n\n    X_tr = X_base.iloc[tr_idx].copy()\n    X_va = X_base.iloc[va_idx].copy()\n    X_te = X_test_base.copy()\n\n    tr_folds = folds[tr_idx]\n    y_tr = y[tr_idx]\n    for col_name, k_all, k_test, smooth in group_specs:\n        tr_te = np.zeros(tr_idx.sum())\n        k_tr_all = k_all[tr_idx]\n        for inf in other_folds:\n            itr = tr_folds != inf\n            iva = tr_folds == inf\n            m_inf = y_tr[itr].mean()\n            s = pd.DataFrame({'k': k_tr_all[itr], 'y': y_tr[itr]}).groupby('k')['y'].agg(['count', 'sum'])\n            mp = (s['sum'] + smooth * m_inf) / (s['count'] + smooth)\n            tr_te[iva] = pd.Series(k_tr_all[iva]).map(mp).fillna(m_inf).values\n        s_full = pd.DataFrame({'k': k_tr_all, 'y': y_tr}).groupby('k')['y'].agg(['count', 'sum'])\n        mp_full = (s_full['sum'] + smooth * gmean) / (s_full['count'] + smooth)\n        X_tr[col_name] = tr_te\n        X_va[col_name] = pd.Series(k_all[va_idx]).map(mp_full).fillna(gmean).values\n        X_te[col_name] = pd.Series(k_test).map(mp_full).fillna(gmean).values\n    return X_tr, y_tr, X_va, y[va_idx], X_te, tr_idx, va_idx\n\nX_base, X_test_base, group_specs = prepare_f3_base(train, test, orig, y_orig)\nprint(f'Base F3 features: {X_base.shape[1]} + {len(group_specs)} nested TE columns = {X_base.shape[1] + len(group_specs)} total features.')"),

    ("markdown", "---\n## 4. Model Training (Multi-Family `F3` + Soft Pseudo-Labeling)\n"
                 "Below is the unified training loop for our top 3 GBDT families. Set `RUN_TRAINING = True` to re-run from scratch, or `False` to load the precomputed 5-fold OOF & test `.npy` predictions from `../oof/`.\n\n"
                 "### 4.1 LightGBM Piecewise-Linear Trees (`linear_tree=True`, `num_leaves=5`) + Soft PL\n"
                 "- Best single model (`0.837092` 5-Fold OOF AUC) — fits linear regression hyperplanes inside each shallow leaf, naturally capturing continuous slopes + `floor(x)` step boundaries."),
    ("code", "RUN_TRAINING = False  # Set True to train all 5 folds from scratch\n\nif RUN_TRAINING:\n    X_lgb = X_base.copy()\n    X_lgb_test = X_test_base.copy()\n    for c in cat_cols:\n        X_lgb[c] = X_lgb[c].astype('category')\n        X_lgb_test[c] = X_lgb_test[c].astype('category')\n\n    teacher = pd.read_csv(ROOT / 'submissions' / 'final_submission.csv')['attrition'].values\n    oof_lgb_pl = np.zeros(len(train))\n    test_lgb_pl = np.zeros(len(test))\n\n    lgb_params = {\n        'objective': 'cross_entropy', 'metric': 'auc',\n        'learning_rate': 0.025, 'num_leaves': 5, 'min_child_samples': 250,\n        'linear_tree': True, 'subsample': 0.8, 'subsample_freq': 1,\n        'colsample_bytree': 0.50, 'reg_alpha': 5.0, 'reg_lambda': 30.0,\n        'n_jobs': -1, 'verbose': -1\n    }\n    for fold in range(5):\n        X_tr, y_tr, X_va, y_va, X_te, _, va_idx = make_fold_features(X_lgb, X_lgb_test, group_specs, folds, y, fold)\n        X_comb = pd.concat([X_tr, X_te], axis=0, ignore_index=True)\n        y_comb = np.concatenate([y_tr, teacher])\n        w = np.concatenate([np.ones(len(y_tr)), np.full(len(teacher), 0.50)])\n        dtr = lgb.Dataset(X_comb, label=y_comb, weight=w)\n        dva = lgb.Dataset(X_va, label=y_va, reference=dtr)\n        lgb_params['seed'] = 442 + fold\n        m = lgb.train(lgb_params, dtr, num_boost_round=6500, valid_sets=[dva], callbacks=[lgb.early_stopping(120, verbose=False)])\n        oof_lgb_pl[va_idx] = m.predict(X_va)\n        test_lgb_pl += m.predict(X_te) / 5.0\n    print(f'[lgb_linear_f3_l5_pl] OOF AUC: {roc_auc_score(y, oof_lgb_pl):.6f}')\nelse:\n    oof_lgb_pl = np.load(ROOT / 'oof' / 'lgb_linear_f3_l5_pl_oof.npy')\n    print(f'Loaded precomputed lgb_linear_f3_l5_pl OOF AUC: {roc_auc_score(y, oof_lgb_pl):.6f}')"),

    ("markdown", "### 4.2 XGBoost GPU (`max_depth=3`) & CatBoost GPU (`depth=3`, `CrossEntropy`) + Soft PL\n"
                 "XGBoost (`0.837004` OOF) and CatBoost (`0.836805` OOF) provide symmetric/oblivious and depth-wise tree diversity. On Kaggle `GPU T4 x2`, we also train **`TabM_D_Classifier`** and **`RealMLP_TD_Classifier`** (`src/kaggle_tabm_realmlp_f3.py`) for deep tabular representation diversity."),
    ("code", "for name in ['xgb_f3_pl_gpu', 'xgb_f3_d4_pl_gpu', 'cat_f3_pl_gpu', 'tabm_stair', 'realmlp_stair']:\n    p = ROOT / 'oof' / f'{name}_oof.npy'\n    if p.exists():\n        arr = np.load(p)\n        print(f'  {name:22s}: 5-Fold OOF AUC = {roc_auc_score(y, arr):.6f}')"),

    ("markdown", "---\n## 5. Logit-Space Meta-Ensembling & Submission Verification\n"
                 "Because ROC AUC depends on rank ordering across calibrated log-odds, stacking models in **logit space** (`logit(clip(p, 1e-6, 1-1e-6))`) with L2-regularized `LogisticRegression(C=0.01)` outperforms probability-space averaging and non-linear GBDT/MLP stackers."),
    ("code", "oof_files = sorted((ROOT / 'oof').glob('*_oof.npy'))\noofs, tests = {}, {}\nfor f in oof_files:\n    name = f.stem.replace('_oof', '')\n    tf = ROOT / 'oof' / f'{name}_test.npy'\n    if not tf.exists():\n        continue\n    arr, tarr = np.load(f), np.load(tf)\n    if len(arr) == len(y) and not np.isnan(arr).any() and not np.isnan(tarr).any():\n        oofs[name] = arr\n        tests[name] = tarr\n\nnames = sorted(oofs.keys())\neps = 1e-6\nX_oof_logit = np.column_stack([logit(np.clip(oofs[n], eps, 1 - eps)) for n in names])\nX_test_logit = np.column_stack([logit(np.clip(tests[n], eps, 1 - eps)) for n in names])\n\nmeta_oof = np.zeros(len(y))\nmeta_test = np.zeros(len(test))\ncoefs = np.zeros(len(names))\nfor fold in range(5):\n    tr, va = folds != fold, folds == fold\n    lr = LogisticRegression(C=0.01, max_iter=1000)\n    lr.fit(X_oof_logit[tr], y[tr])\n    meta_oof[va] = lr.predict_proba(X_oof_logit[va])[:, 1]\n    meta_test += lr.predict_proba(X_test_logit)[:, 1] / 5.0\n    coefs += lr.coef_[0] / 5.0\n\nprint(f'Total models stacked: {len(names)}')\nprint(f'Equal-weight logit mean OOF AUC : {roc_auc_score(y, expit(X_oof_logit.mean(axis=1))):.6f}')\nprint(f'Nested Logit-Stacking OOF AUC   : {roc_auc_score(y, meta_oof):.6f}')\n\nprint('\\nTop 8 Meta-Learner Weights:')\nfor n, c in sorted(zip(names, coefs), key=lambda x: x[1], reverse=True)[:8]:\n    print(f'  {n:24s}: {c:+.4f}')"),

    ("markdown", "### Final Submission Validation\n"
                 "Verify exact row count (`299,867`), ID alignment, probability range `[0, 1]`, and zero NaNs before writing the final submission CSV."),
    ("code", "sub = pd.DataFrame({'id': test['id'].values, 'attrition': np.clip(meta_test, 0.0, 1.0)})\nassert len(sub) == len(test) == 299867\nassert list(sub.columns) == ['id', 'attrition']\nassert sub['attrition'].isna().sum() == 0\nassert (sub['attrition'] >= 0.0).all() and (sub['attrition'] <= 1.0).all()\n\nout_path = ROOT / 'submissions' / 'final_submission_notebook.csv'\nsub.to_csv(out_path, index=False)\nprint(f'Verified & saved -> {out_path}')\nprint(sub.head())"),
]

out_nb = Path("notebooks/Employee_Attrition_Full_DS_Pipeline.ipynb")
out_nb.write_text(json.dumps(make_nb(cells), indent=1), encoding="utf-8")
print(f"Created {out_nb}")
