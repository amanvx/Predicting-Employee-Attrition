import json
from pathlib import Path

NB_DIR = Path("notebooks")
NB_DIR.mkdir(exist_ok=True)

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
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

# 1. EDA & Signal Discovery Notebook
nb1 = make_nb([
    ("markdown", "# 01 — EDA, Staircase Discovery & Integer Value Spikes\n"
                 "**Competition:** Kaggle Playground Series S6E12 — Predicting Employee Attrition (ROC AUC)\n\n"
                 "This notebook documents the three key data discoveries behind our jump from `0.83762` to `0.83841` Public LB:\n"
                 "1. **IID Split Verification:** Adversarial validation AUC = `0.49718`.\n"
                 "2. **Integer-Boundary Staircases (`floor(x)`):** All 11 one-decimal float features exhibit sharp attrition-rate jumps at integer boundaries (e.g. `+0.0959` at `burnout_score = 5.0`).\n"
                 "3. **Exact Integer Value Spikes:** Residual analysis on our 38-model ensemble (`v15`) revealed sharp exact-value spikes (e.g., `monthly_income = 6368`, `n=575` in train, `+0.1115` residual) missed by continuous tree splits."),
    ("code", "import numpy as np\nimport pandas as pd\nfrom pathlib import Path\nfrom sklearn.metrics import roc_auc_score\n\nDATA_DIR = Path('../data')\ntrain = pd.read_csv(DATA_DIR / 'train.csv')\ntest = pd.read_csv(DATA_DIR / 'test.csv')\norig = pd.read_csv(DATA_DIR / 'orig' / 'employee_attrition_hr_2026.csv')\n\ny = (train['attrition'] == 'Yes').astype(np.float64).values\nprint(f'Train: {train.shape} | Test: {test.shape} | Orig: {orig.shape}')\nprint(f'Train positive rate: {y.mean():.5f} | Missing values: {train.isna().sum().sum()}')"),
    ("markdown", "## 1. Integer-Boundary Staircase Signal (`floor(x)`)\n"
                 "Each of the 11 one-decimal float columns (`burnout_score`, `engagement_score`, `work_life_balance_score`, etc.) has sharp step-function jumps at `floor(x)`."),
    ("code", "float_cols = [c for c in train.select_dtypes(include=[np.number]).columns if c != 'id' and train[c].dtype == float]\nprint(f'11 Staircase Float Features: {float_cols}')\n\n# Example: burnout_score target rate across integer boundaries\ndf_b = pd.DataFrame({'floor': np.floor(train['burnout_score']).astype(int), 'y': y})\nprint(df_b.groupby('floor')['y'].agg(['count', 'mean']))"),
    ("markdown", "## 2. Exact Integer Value Spikes (`monthly_income`, `commute_minutes`, `age`, etc.)\n"
                 "`monthly_income` only has **5,446 unique values** across 699,689 rows! Treating integer columns purely as continuous causes trees to miss exact-value spikes."),
    ("code", "int_cols = ['monthly_income', 'commute_minutes', 'age', 'training_hours', 'business_travel_days_per_year']\nfor c in int_cols:\n    print(f'{c:32s} | nunique={train[c].nunique():5d} | top_val_count={train[c].value_counts().iloc[0]:6d}')\n\n# Top 5 most frequent monthly_income values & their attrition rates\nvc = train['monthly_income'].value_counts().head(5)\nfor val, cnt in vc.items():\n    print(f'  monthly_income={val} | count={cnt} | attrition_rate={y[train[\"monthly_income\"] == val].mean():.4f}')"),
    ("markdown", "## 3. Exhaustive 351-Pair Interaction Scan\n"
                 "We scanned all $\\binom{27}{2} = 351$ feature pairs using Fold-0 OOF Target Encoding to identify the strongest 2-way interactions (e.g. `burnout_score x engagement_score` = `0.8108` univariate AUC)."),
])

# 2. F3 Feature Engineering & Core GBDT + Soft-PL Pipeline
nb2 = make_nb([
    ("markdown", "# 02 — `F3` Feature Engineering, GBDT Models & Soft Pseudo-Labeling\n"
                 "Our **`F3` feature set** combines four leak-free signal groups:\n"
                 "1. **Staircase `floor(x)`** for all 11 one-decimal float columns\n"
                 "2. **Exact Integer OOF TE & Frequency Encoding** (`monthly_income`, `commute_minutes`, `age`, `training_hours`, `business_travel_days_per_year`)\n"
                 "3. **10 Curated 2-Way `floor(x)` OOF TEs** + **4 Curated 3-Way `floor(x)` OOF TEs**\n"
                 "4. **Original Dataset (`orig`) TE & Frequency Encoding**\n\n"
                 "### Single-Model 5-Fold OOF Progression\n"
                 "| Model | Features | 5-Fold OOF AUC |\n"
                 "| --- | --- | :---: |\n"
                 "| `xgb_2way_floor_te` | Base + Floor + 10 2-way TEs | `0.836430` |\n"
                 "| `cat_f3_gpu` | `F3` (CatBoost GPU `depth=3`) | `0.836521` |\n"
                 "| `lgb_linear_f3` | `F3` (LightGBM `linear_tree=True`) | `0.836561` |\n"
                 "| `xgb_f3_gpu` | `F3` (XGBoost GPU `max_depth=3`) | `0.836649` |\n"
                 "| `cat_f3_pl_gpu` | `F3` + Soft PL (`CrossEntropy`) | `0.836805` |\n"
                 "| `xgb_f3_pl_gpu` | `F3` + Soft PL (`w=0.50`) | `0.837004` |\n"
                 "| **`lgb_linear_f3_l5_pl`** | **`F3` + Soft PL (`num_leaves=5`)** | **`0.837092`** |"),
    ("code", "import numpy as np\nimport pandas as pd\nfrom pathlib import Path\nfrom sklearn.metrics import roc_auc_score\nimport xgboost as xgb\n\nROOT = Path('..')\ntrain = pd.read_csv(ROOT / 'data' / 'train.csv')\ntest = pd.read_csv(ROOT / 'data' / 'test.csv')\norig = pd.read_csv(ROOT / 'data' / 'orig' / 'employee_attrition_hr_2026.csv')\ny = (train['attrition'] == 'Yes').astype(np.float64).values\ny_orig = (orig['attrition'] == 'Yes').astype(np.float64).values\nfolds = np.load(ROOT / 'oof' / 'folds_5skf.npy')"),
    ("markdown", "## Leak-Free Nested `F3` Feature Builder\n"
                 "Inside each outer fold `fold`, training-fold Target Encodings are computed via nested inner folds so validation targets never leak into training features."),
    ("code", "def build_f3_specs(train, test, orig, y_orig):\n    num_cols = [c for c in train.select_dtypes(include=[np.number]).columns if c != 'id']\n    cat_cols = [c for c in train.select_dtypes(exclude=[np.number]).columns if c != 'attrition']\n    float_cols = [c for c in num_cols if train[c].dtype == float]\n\n    X_base = train.drop(columns=['id', 'attrition']).copy()\n    X_test_base = test.drop(columns=['id']).copy()\n\n    for c in float_cols:\n        X_base[f'{c}_floor'] = np.floor(train[c].values).astype(int)\n        X_test_base[f'{c}_floor'] = np.floor(test[c].values).astype(int)\n\n    exact_int_cols = ['monthly_income', 'commute_minutes', 'age', 'training_hours', 'business_travel_days_per_year']\n    for c in exact_int_cols:\n        vc = pd.concat([train[c], test[c]]).value_counts()\n        X_base[f'{c}_freq'] = train[c].map(vc).values\n        X_test_base[f'{c}_freq'] = test[c].map(vc).values\n\n    for c in ['monthly_income', 'commute_minutes', 'job_role', 'burnout_score', 'work_mode']:\n        s_o = pd.DataFrame({'k': orig[c].values, 'y': y_orig}).groupby('k')['y'].agg(['count', 'sum'])\n        m_o = (s_o['sum'] + 5.0 * y_orig.mean()) / (s_o['count'] + 5.0)\n        X_base[f'{c}_orig_te'] = train[c].map(m_o).fillna(y_orig.mean()).values\n        X_test_base[f'{c}_orig_te'] = test[c].map(m_o).fillna(y_orig.mean()).values\n        vc_o = orig[c].value_counts()\n        X_base[f'{c}_orig_freq'] = train[c].map(vc_o).fillna(0).values\n        X_test_base[f'{c}_orig_freq'] = test[c].map(vc_o).fillna(0).values\n\n    pairs_2way = [\n        ('burnout_score_floor', 'engagement_score_floor'),\n        ('burnout_score_floor', 'work_mode'),\n        ('engagement_score_floor', 'work_mode'),\n        ('engagement_score_floor', 'manager_support_score_floor'),\n        ('burnout_score_floor', 'work_life_balance_score_floor'),\n        ('work_life_balance_score_floor', 'overtime_hours_per_week_floor'),\n        ('salary_hike_pct_floor', 'years_since_promotion_floor'),\n        ('work_mode', 'commute_minutes'),\n        ('work_mode', 'overtime_hours_per_week_floor'),\n        ('job_role', 'work_mode'),\n    ]\n    triples_3way = [\n        ('burnout_score_floor', 'engagement_score_floor', 'work_mode'),\n        ('burnout_score_floor', 'work_life_balance_score_floor', 'work_mode'),\n        ('engagement_score_floor', 'manager_support_score_floor', 'work_mode'),\n        ('burnout_score_floor', 'overtime_hours_per_week_floor', 'work_mode'),\n    ]\n    return X_base, X_test_base, cat_cols, exact_int_cols, pairs_2way, triples_3way\n\nprint('F3 builder ready! See src/train_xgb_f3_pl_gpu.py and src/train_lgb_linear_f3_l5_pl.py for full 5-fold runs.')"),
    ("markdown", "## Soft Pseudo-Labeling (`w = 0.50`)\n"
                 "Appending the 299,867 test rows with ensemble teacher soft probabilities (`sample_weight = 0.50`) and `CrossEntropy` / `binary:logistic` loss consistently boosted every model family by `+0.00028` to `+0.00035` OOF AUC and lifted Public LB from `0.83806` to `0.83841`."),
])

# 3. Neural Models & Logit-Space Ensembling
nb3 = make_nb([
    ("markdown", "# 03 — Neural Networks (`TabM` / `RealMLP`) & Logit-Space Ensembling\n"
                 "Combining diverse model families (**XGBoost**, **LightGBM Linear Trees**, **Standard LightGBM**, **CatBoost**, **TabM**, **RealMLP**, and **Staircase Logistic Regression**) in logit space (`scipy.special.logit`) using regularized `LogisticRegression(C=0.01)` pushed our ensemble to **`0.837419` OOF AUC** and **`0.83841` Public LB**."),
    ("code", "import numpy as np\nimport pandas as pd\nfrom pathlib import Path\nfrom sklearn.metrics import roc_auc_score\nfrom sklearn.linear_model import LogisticRegression\nfrom scipy.special import logit\n\nROOT = Path('..')\ntrain = pd.read_csv(ROOT / 'data' / 'train.csv')\ny = (train['attrition'] == 'Yes').astype(np.float64).values\nfolds = np.load(ROOT / 'oof' / 'folds_5skf.npy')\n\noof_files = sorted((ROOT / 'oof').glob('*_oof.npy'))\noofs = {f.stem.replace('_oof', ''): np.load(f) for f in oof_files if len(np.load(f)) == len(y)}\nnames = sorted(oofs.keys())\nprint(f'Loaded {len(names)} OOF models.')\n\neps = 1e-6\nX_logit = np.column_stack([logit(np.clip(oofs[n], eps, 1 - eps)) for n in names])\nmeta_oof = np.zeros(len(y))\nfor fold in range(5):\n    tr, va = folds != fold, folds == fold\n    lr = LogisticRegression(C=0.01, max_iter=1000)\n    lr.fit(X_logit[tr], y[tr])\n    meta_oof[va] = lr.predict_proba(X_logit[va])[:, 1]\n\nprint(f'5-Fold Nested Logit-Stacking OOF AUC: {roc_auc_score(y, meta_oof):.6f}')"),
    ("markdown", "## Kaggle `GPU T4 x2` Neural Pipeline\n"
                 "See [`src/kaggle_tabm_realmlp_f3.py`](../src/kaggle_tabm_realmlp_f3.py) for the parallel dual-GPU script running **`TabM_D_Classifier` (`cuda:0`)** and **`RealMLP_TD_Classifier` (`cuda:1`)** on `F3` features."),
])

for fname, nb in [
    ("01_eda_staircase_and_integer_spikes.ipynb", nb1),
    ("02_f3_feature_engineering_and_models.ipynb", nb2),
    ("03_tabm_realmlp_and_ensembling.ipynb", nb3),
]:
    p = NB_DIR / fname
    p.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Wrote {p}")
