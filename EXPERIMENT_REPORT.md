# Experiment & Research Log — Kaggle Playground Series S6E12 (Predicting Employee Attrition)

**Goal:** Top 6 / Top 10 on Leaderboard (Target ROC AUC: `0.83907+`)  
**Evaluation Metric:** ROC AUC  
**Dataset:** `train.csv` (699,689 rows, 29 cols), `test.csv` (299,867 rows, 28 cols), 0 missing values, 17.79% positive rate (`attrition == "Yes"`).

---

## 1. Data Audit & Validation Design
- **Adversarial Validation (`src/eda_deep.py`):** 3-fold XGBoost classifying `train` vs `test` achieved **0.49718 AUC** — confirming `train` and `test` are IID from the exact same distribution with zero covariate shift.
- **ID Leakage Check:** `id` univariate ROC AUC = **0.49942** (purely sequential row index; excluded from features).
- **CV Scheme (`src/utils.py`):** Locked 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` saved in `oof/folds_5skf.npy` so every model and ablation is compared apples-to-apples without leakage.

---

## 2. Methodology & Model Architectures Used
To maximize genuine model diversity and capture both smooth additive trends and low-order non-linear interactions, we evaluate five distinct model families on the identical 5-fold CV split:
1. **LightGBM (`LGBMClassifier`, leaf-wise GBDT):**
   - Grows trees leaf-wise (`num_leaves`) with Fisher exact optimal categorical partitioning (`cat_smooth`, `min_data_per_group`).
   - Tested at `num_leaves=63` (baseline), `num_leaves=3` (2-way interactions), and `num_leaves=4` (regularized 3-way interactions).
2. **XGBoost (`XGBClassifier`, depth-wise histogram GBDT):**
   - Uses `tree_method="hist"` with native `enable_categorical=True` (`feature_types`) and L1/L2 leaf regularization (`reg_alpha`, `reg_lambda`, `min_child_weight`).
   - Tested at `max_depth=6` (baseline), `max_depth=2` (`xgb_d2`), and `max_depth=3` (`xgb_d3`).
3. **CatBoost (`CatBoostClassifier`, symmetric/oblivious GBDT):**
   - Builds symmetric oblivious trees where all nodes at a given depth share the same split condition, combined with online ordered target statistics (`max_ctr_complexity=2`) for categorical combinations.
   - Tested at `depth=3` (`cat_d3`).
4. **Spline + One-Hot Logistic Regression (`SplineTransformer` + `LogisticRegression`):**
   - Pure smooth additive baseline (cubic B-splines on standardized continuous features + one-hot categoricals) to measure how much signal is purely 1D additive (`0.832208` AUC).
5. **Logit-Space Meta-Ensembling (`src/ensemble.py`):**
   - Transforms each model's OOF and test probabilities to log-odds (`logit(p) = log(p / (1 - p))`) and fits a nested-CV `LogisticRegression` meta-learner (and compares against non-negative Powell AUC optimization). Blending in logit space avoids probability compression near 0 and 1.

---

## 3. Key Hypotheses & Ablation Findings

### Hypothesis A: Domain Feature Engineering & High-Cardinality Interactions (`fe_lgb_v1`)
- **What we tried:** Created 88 engineered features (psychological composites, compensation z-scores, tenure ratios, interaction categoricals like `role_level` with 125 categories and `wm_role` with 75 categories, plus OOF target encoding).
- **Result:** 5-fold OOF AUC **dropped** from `0.835202` (`baseline_lgb`) to **`0.833352`** (`-0.001850`).
- **Why it failed:** LightGBM's `num_leaves=63` heavily split on `role_level` (6,150 splits) and `wm_role` (4,231 splits), memorizing noise in 125-way categorical partitions.

### Hypothesis B: Smooth Additive vs. Shallow Interaction Structure (`ablate_fe.py`, `test_stumps.py`, `ablate_top10.py`)
- **Observation:** A pure 1D Spline + OHE Logistic Regression (`baseline_spline_lr`) achieved **0.832208** OOF AUC, and `burnout_score - engagement_score` alone achieved **0.81260** univariate AUC.
- **Fold-0 Depth Ablation (LightGBM):**
  - `num_leaves=63, mcs=50`: `0.835128`
  - `num_leaves=31, mcs=100`: `0.835429`
  - `num_leaves=15, mcs=200`: `0.835698`
  - `num_leaves=10, mcs=300`: `0.835991`
  - `num_leaves=7, mcs=400`: `0.836038`
  - `num_leaves=5, mcs=500`: `0.836178`
  - `num_leaves=2, mcs=500` (stumps): `0.835561`
  - **`num_leaves=3, mcs=500, cat_smooth=50`: `0.836400`** (`+0.001272` over `num_leaves=63`!)
- **Fold-0 Feature Ablation at `num_leaves=3` (`ablate_top10.py`):**
  - `raw (leaves=3)`: **`0.836430`**
  - `raw + OOF_TE + top_z`: `0.836371`
  - `raw + count_enc`: `0.836342`
  - `raw + OOF_TE`: `0.836310`
  - `raw (leaves=3, extra_trees=True)`: `0.835385`
- **Conclusion:** On this synthetic dataset, the true signal is dominated by smooth 1-way, 2-way, and 3-way effects with synthetic label noise. Deep trees overfit label noise, and extra correlated engineered features dilute `colsample_bytree` without adding information beyond what shallow trees already extract from raw features.

---

## 3. Model Progression Ledger (5-Fold Stratified CV)

| Model | Script | Key Config | 5-Fold OOF ROC AUC | Status |
| --- | --- | --- | :---: | --- |
| `baseline_spline_lr` | `src/test_linear.py` | Spline + OHE LogisticRegression | `0.832208` | Done |
| `fe_lgb_v1` | `src/train_lgb_fe.py` | `leaves=63` + high-card interaction cats | `0.833352` | Done (Overfit) |
| `baseline_lgb` | `src/baseline_lgb.py` | Raw features, `num_leaves=63` | `0.835202` | Done |
| `baseline_xgb` | `src/baseline_xgb.py` | Raw features, `max_depth=6` | `0.835494` | Done |
| `xgb_d2` | `src/train_xgb_d2.py` | Raw features, `max_depth=2, mcw=200` | `0.836264` | Done |
| `lgb_l3` | `src/train_lgb_l3.py` | Raw features, `num_leaves=3, mcs=500` | `0.836292` | Done |
| `lgb_l3_v2` | `src/train_lgb_l3_v2.py` | `num_leaves=3, lr=0.03, cat_smooth=50` | `0.836325` | Done |
| **`xgb_d3`** | `src/train_xgb_d3.py` | `max_depth=3, mcw=500, l2=50, col=0.4` | **`0.836332`** | Done |
| `cat_d3` | `src/train_cat_d3.py` | CatBoost `depth=3, l2=20, ctr=2` | `0.835987` | Done |
| `lgb_l4` | `src/train_lgb_l4.py` | LightGBM `num_leaves=4, mcs=800, l2=50` | `0.836282` | Done |
| `hgb_l5` | `src/train_hgb.py` | Sklearn `HistGradientBoostingClassifier` | `0.835607` | Done |
| `xgb_d4` | `src/train_xgb_d4.py` | XGBoost `max_depth=4, mcw=1000, l2=80` | `0.836104` | Done |
| `cat_d2` | `src/train_cat_d2.py` | CatBoost `depth=2, l2=15, ctr=2` | `0.836112` | Done |
| `xgb_d3_v2` | `src/train_xgb_d3_v2.py` | XGBoost `max_depth=3, lr=0.03, mcw=700` | `0.836308` | Done |
| `lgb_l3_v3` | `src/train_lgb_l3_v3.py` | LightGBM `leaves=3, max_bin=511, cat_smooth=80` | `0.836357` | Done |
| `lgb_linear_l4` | `src/train_lgb_linear.py` | LightGBM `linear_tree=True, leaves=4, l_lam=25` | `0.836394` | Done |
| `lgb_linear_l4_v2` | `src/train_lgb_linear_v2.py` | LightGBM `linear_tree=True, max_bin=511, lr=0.025` | `0.836403` | Done |
| **`xgb_optuna_gpu`** | `src/train_xgb_optuna.py` | Optuna-tuned XGBoost CUDA (`depth=3, reg_alpha=29.15, max_bin=512`) | **`0.836419`** | **Best Single Model (2m53s on RTX 3050)** |
| `lgb_linear_l5` | `src/train_lgb_linear_l5.py` | LightGBM `linear_tree=True, leaves=5, l_lam=30` | `0.836370` | Done |
| `cat_gpu_d3` | `src/train_cat_gpu.py` | CatBoost GPU (`depth=3, l2=82.5, rs=2.91, bt=1.20, bc=128`) | `0.836164` | Done |
| `xgb_optuna_orig` | `src/train_xgb_optuna_orig.py` | Optuna XGBoost CUDA + 1x original HR dataset | `0.836383` | Done |
| `cat_gpu_d2` | `src/train_cat_gpu_d2.py` | CatBoost GPU (`depth=2, l2=82.5, rs=2.91, bt=1.20, bc=128`) | `0.836166` | Best CatBoost Model |
| `realmlp_kaggle` | `kaggle_gpu_realmlp_tabm.ipynb` | Kaggle T4x2 `RealMLP_TD_Classifier` | `0.833097` | Done |
| `tabm_kaggle` | `kaggle_gpu_realmlp_tabm.ipynb` | Kaggle T4x2 `TabM_D_Classifier` | `0.833230` | Done (`+0.1451` meta weight!) |
| **`staircase_lr`** | `src/train_stair_lr.py` | Staircase `OHE(floor(x))` + LogisticRegression | `0.835317` | Done |
| `staircase_poly2_lr` | `src/train_stair_poly2.py` | 2-way sparse interactions on `OHE(floor(x))` | `0.834157` | Done |
| `halnet_stair` | Kaggle T4x2 | Hybrid Additive + Gated Interaction Net (staircase) | `0.830561` | Done |
| `cat_stair_d3` | Kaggle T4x2 | CatBoost GPU (`depth=3`) + `floor(x)` cats + `frac(x)` | `0.836224` | Done |
| **`cat_stair_d2`** | Kaggle T4x2 | CatBoost GPU (`depth=2`) + `floor(x)` cats + `frac(x)` | **`0.836226`** | **Best CatBoost** |
| **`xgb_stair_gpu`** | `src/train_xgb_stair_gpu.py` | Optuna XGBoost CUDA + `floor(x)` cats + `frac(x)` | `0.836311` | **#1 ensemble weight (`+0.2153`)** |
| `lgb_stair_linear_l4` | `src/train_lgb_stair_linear.py` | LightGBM `linear_tree=True` + `floor(x)` cats + `frac(x)` | `0.836274` | Done |
| `lgb_stair_l3` | `src/train_lgb_stair_l3.py` | LightGBM `leaves=3` + `floor(x)` cats + `frac(x)` | `0.836258` | Done |
| `xgb_stair_d4` | `src/train_xgb_stair_d4.py` | XGBoost CUDA `depth=4` + `floor(x)` cats + `frac(x)` | `0.836272` | Done |
| `xgb_stair_kaggle` | Kaggle T4x2 | XGBoost CUDA `depth=3` + `floor(x)` cats + `frac(x)` | `0.836322` | Done |
| `realmlp_stair` | Kaggle T4x2 | `RealMLP_TD` + `floor(x)` cats + `frac(x)` | `0.835716` | Done (`+0.002619` over raw RealMLP!) |
| **`tabm_stair`** | Kaggle T4x2 | `TabM_D` + `floor(x)` cats + `frac(x)` | `0.836162` | **#1 ensemble weight (`+0.2000`)** |
| **`xgb_2way_floor_te`** | `src/train_xgb_2way_te.py` | Optuna XGB CUDA + 10 curated 2-way `floor(x)` TEs (`max_bin=1024`) | `0.836430` | Done |
| **`lgb_linear_2way_te`** | `src/train_lgb_linear_2way_te.py` | LightGBM `linear_tree=True` + 10 curated 2-way `floor(x)` TEs | `0.836411` | Done |
| `cat_2way_floor_te` | `src/train_cat_2way_te.py` | CatBoost GPU (`depth=3`) + 10 curated 2-way `floor(x)` TEs | `0.836207` | Done |
| **`lgb_linear_f3`** | `src/train_lgb_linear_f3.py` | LightGBM `linear_tree=True` + **F3** (Exact Int TE/Freq + 2/3-way Floor TEs + Orig TE/Freq) | **`0.836561`** | Done (`+0.000150` over 2way_te!) |
| **`xgb_f3_gpu`** | `src/train_xgb_f3_gpu.py` | XGBoost CUDA (`max_depth=3`) + **F3** features | **`0.836649`** | **Best non-PL single model** |
| `lgb_f3_l4` | `src/train_lgb_f3_l4.py` | Standard LightGBM (`num_leaves=15`) + **F3** features | `0.836459` | Done |
| **`cat_f3_gpu`** | `src/train_cat_f3_gpu.py` | CatBoost GPU (`depth=3`) + **F3** features | **`0.836521`** | **Best CatBoost (`+0.000295`!)** |
| **`lgb_linear_f3_pl`** | `src/train_lgb_linear_f3_pl.py` | LightGBM `linear_tree=True` + **F3** + Soft Pseudo-Labels (`w=0.50`) | **`0.836896`** | **#1 ensemble weight (`+0.3769`)** |
| **`lgb_f3_l4_pl`** | `src/train_lgb_f3_l4_pl.py` | Standard LightGBM (`num_leaves=15`) + **F3** + Soft Pseudo-Labels (`w=0.50`) | `0.836827` | **#3 ensemble weight (`+0.2895`)** |
| **`xgb_f3_pl_gpu`** | `src/train_xgb_f3_pl_gpu.py` | XGBoost CUDA (`max_depth=3`) + **F3** + Soft Pseudo-Labels (`w=0.50`) | **`0.837004`** | **#1 single model & #1 weight (`+0.3259`)** |
| **`xgb_f3_d4_pl_gpu`** | `src/train_xgb_f3_d4_pl_gpu.py` | XGBoost CUDA (`max_depth=4`) + **F3** + Soft Pseudo-Labels (`w=0.50`) | `0.836984` | **#3 weight (`+0.2771`)** |
| **`lgb_linear_f3_l8_pl`** | `src/train_lgb_linear_f3_l8_pl.py` | LightGBM `linear_tree=True` (`num_leaves=8`) + **F3** + Soft PL (`w=0.50`) | `0.836990` | Done (`+0.1882` weight) |
| **`lgb_linear_f3_l3_pl`** | `src/train_lgb_linear_f3_l3_pl.py` | LightGBM `linear_tree=True` (`num_leaves=3`) + **F3** + Soft PL (`w=0.50`) | `0.837029` | **#2 single model** |
| **`cat_f3_pl_gpu`** | `src/train_cat_f3_pl_gpu.py` | CatBoost GPU (`CrossEntropy`, `depth=3`) + **F3** + Soft PL (`w=0.50`) | **`0.836805`** | **Best CatBoost (`+0.2742` weight in v28)** |
| **`lgb_linear_f3_orig_pl`** | `src/train_lgb_linear_f3_orig_pl.py` | LightGBM `linear_tree=True` + **F3** + Orig HR (`w=2.0`) + Soft PL (`w=0.50`) | **`0.836858`** | Done (`+0.1795` weight in v29) |
| **`tabm_f3`** | `src/kaggle_tabm_realmlp_f3.py` | Kaggle T4x2 `TabM_D_Classifier` + **F3** features | **`0.836556`** | **#1 NN (`+0.000394` over `tabm_stair`, `+0.1187` weight)** |
| **`realmlp_f3`** | `src/kaggle_tabm_realmlp_f3.py` | Kaggle T4x2 `RealMLP_TD_Classifier` + **F3** features | **`0.836182`** | **Done (`+0.000466` over `realmlp_stair`, `+0.0836` weight)** |
| **`plr_resnet_f3_pl`** | `src/kaggle_plr_resnet_f3_pl.py` | PyTorch `PLRResNet` + **F3** + `v28_catpl` Soft-PL (`w=0.50`) | `0.835618` | **Done (`+0.1184` weight in v30!)** |
| **`hierglm_parzen`** | `src/train_hierboost_parzen.py` | Orig-5k Parzen-RBF (`h=0.35,0.70,1.40`) + Nested HAL L1/L2/L3 GLM | `0.834300` | **Done (Parzen-RBF `h=0.70` alone = `0.823004`)** |
| **`hierboost_xgb3`** | `src/train_hierboost_parzen.py` | XGBoost CUDA `depth=3` + `hierglm` base_margin + Parzen-RBF + HAL | **`0.836917`** | **Best non-PL single model (`+0.000268` over `xgb_f3_gpu`!)** |
| **`hierboost_cat4`** | `src/train_hierboost_parzen.py` | CatBoost GPU `depth=4` + `hierglm_margin` + Parzen-RBF + HAL | **`0.836559`** | **Best non-PL CatBoost (`+0.0633` weight in v31)** |

---

## 5. Ensemble & Leaderboard Tracking

| Ensemble / Submission | Models Included | 5-Fold OOF AUC | Public LB | Notes |
| --- | --- | :---: | :---: | --- |
| `ensemble_meta_logit` (v1) | 6 models (`lgb_l3`, `xgb_d2`, baselines) | `0.836377` | `0.83762` | Rank #779 |
| `ensemble_meta_logit` (v2) | + `lgb_l3_v2` (7 models) | `0.836398` | *Not submitted* | Local CV `+0.000021` |
| `ensemble_meta_logit` (v3) | + `cat_d3`, `xgb_d3`, `lgb_l4` (10 models) | `0.836497` | *Not submitted* | `+0.000120` over v1 |
| `ensemble_meta_logit` (v4) | + `xgb_d4`, `hgb_l5` (12 models) | `0.836522` | *Not submitted* | `+0.000145` over v1 |
| `ensemble_meta_logit` (v5) | + `cat_d2`, `xgb_d3_v2`, `lgb_l3_v3` (15 models) | `0.836544` | `0.83771` | Rank #783 (`+0.00009` LB) |
| `ensemble_meta_logit` (v6) | + `lgb_linear_l4` (16 models) | `0.836560` | *Not submitted* | Piecewise-linear trees added `+0.000016` |
| `ensemble_meta_logit` (v7) | + `lgb_linear_l4_v2`, `xgb_optuna_gpu` (18 models) | `0.836590` | *Not submitted* | `+0.000213` over v1 |
| `ensemble_meta_logit` (v8) | + `lgb_linear_l5`, `cat_gpu_d3` (20 models) | `0.836601` | `0.83780` | `+0.00009` LB over v5 |
| `ensemble_meta_logit` (v9) | + `xgb_optuna_orig`, `cat_gpu_d2` (22 models) | `0.836611` | *Not submitted* | `+0.000234` over v1 |
| `ensemble_meta_logit` (v10) | + `realmlp_kaggle`, `tabm_kaggle` (24 models) | `0.836620` | `0.83781` | Rank #765 |
| `ensemble_meta_logit` (v11) | + `staircase_lr` (25 models) | `0.836645` | *Not submitted* | `+0.000025` |
| `ensemble_meta_logit` (v12) | + `staircase_poly2_lr`, `halnet_stair`, `cat_stair_d3`, `cat_stair_d2` (29 models) | `0.836705` | `0.83791` | `+0.00010` LB over v10 |
| `ensemble_meta_logit` (v13) | + `xgb_stair_gpu`, `lgb_stair_linear_l4` (31 models) | `0.836746` | `0.83795` | 6th consecutive PB! |
| `ensemble_meta_logit` (v14) | + `lgb_stair_l3`, `xgb_stair_d4`, `xgb_stair_kaggle`, `realmlp_stair`, `tabm_stair` (36 models) | `0.836761` | `0.83795` | Stronger 5-fold CV |
| `ensemble_meta_logit` (v15) | + `xgb_2way_floor_te`, `lgb_linear_2way_te` (38 models) | `0.836810` | `0.83806` | **Broke `0.83800` LB (`+0.00011` LB)** |
| `ensemble_meta_logit` (v16) | + `cat_2way_floor_te`, `lgb_linear_f3` (40 models) | `0.837021` | *Not submitted* | **Broke `0.83700` OOF (`+0.000211` OOF)** |
| `ensemble_meta_logit` (v17) | + `xgb_f3_gpu` (41 models) | `0.837060` | *Not submitted* | `+0.000039` OOF |
| `ensemble_meta_logit` (v18) | + `lgb_f3_l4` (42 models, tuned `C=0.01`) | `0.837066` | *Not submitted* | Tuned meta-regularization `C=0.01` |
| `ensemble_meta_logit` (v19) | + `lgb_linear_f3_pl` (43 models) | `0.837147` | `0.83833` | **+0.00027 LB jump from Soft-PL + F3!** |
| **`ensemble_meta_logit` (v20)** | + `lgb_f3_l4_pl` (44 models) | **`0.837210`** | **`0.83837`** | **New LB PB!** |
| `ensemble_meta_logit` (v21) | + `cat_f3_gpu` (45 models) | `0.837201` | *Not submitted* | `cat_f3_gpu` `+0.1598` weight |
| **`ensemble_meta_logit` (v22)** | + `xgb_f3_pl_gpu` (46 models) | `0.837293` | **`0.83841`** | **New LB PB (`+0.00004` LB over v20)!** |
| `ensemble_meta_logit` (v23) | + `xgb_f3_d4_pl_gpu` (47 models) | `0.837316` | *Not submitted* | `+0.000023` OOF |
| **`ensemble_meta_logit` (v24)** | + `lgb_linear_f3_l8_pl` (48 models) | `0.837344` | **`0.83841`** | Tied LB PB (`0.83841`) |
| **`ensemble_meta_logit` (v25)** | + `lgb_linear_f3_l5_pl` (49 models, `0.837092` best single!) | **`0.837383`** | `0.83839` | `+0.000039` OOF |
| `v26_balanced` | Convex blend (45% clean + 25% XGB PL + 20% LGBM PL + 10% TabM) | `0.837185` | `0.83833` | Confirmed LogReg(C=0.01) beats manual convex |
| **`ensemble_meta_logit` (v27)** | + `lgb_linear_f3_l3_pl` (50 models) | **`0.837404`** | `0.83837` | Collinear LGBM PLs over-weighted |
| **`v28_catpl`** | Family-balanced 48 models + `cat_f3_pl_gpu` (`0.836805`) | `0.837376` | **`0.83842`** | **New LB PB! Balanced XGB + LGBM + CatBoost + TabM** |
| **`v29_nn_f3`** | Family-balanced 51 models (`v28` + `lgb_linear_f3_orig_pl` + `tabm_f3` + `realmlp_f3`) | `0.837388` | **`0.83845`** | **New LB PB (`+0.00003` over v28)! `tabm_f3` (`+0.1187`) is #1 non-PL weight** |
| **`v30_plr_pl`** | Family-balanced 52 models (`v29` + `plr_resnet_f3_pl`) | **`0.837395`** | **`0.83847`** | **New LB PB (`+0.00002` over v29)! `plr_resnet_f3_pl` got `+0.1184` meta-weight** |
| **`v31_hierboost`** | Family-balanced 55 models (`v30` + `hierglm_parzen` + `hierboost_xgb3` + `hierboost_cat4`) | **`0.837417`** | **`0.83849`** | **New LB PB (`+0.00002` over v30)! `hierboost_xgb3` got `+0.1500` meta-weight** |

---

## 5. Next Planned Experiments
1. Complete `cat_d3` (symmetric oblivious trees) and `lgb_l4` (regularized 4-leaf LightGBM), then re-run `src/ensemble.py`.
2. Train `hgb_l5` (`HistGradientBoostingClassifier`) for an independent binning/splitting family.
3. Test **Original Dataset Augmentation** (`uditjain13/employee-attrition-and-hr-analytics-2026`) if provided.
4. Test **CatBoost `depth=4`** and **Multi-Seed Bagging + Rank/Logit Meta-Ensembling**.
