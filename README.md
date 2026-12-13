# Kaggle Playground Series S6E12 — Predicting Employee Attrition

End-to-end machine learning pipeline, ablation studies, and multi-family ensembling for **Kaggle Playground Series Season 6, Episode 12 (Predicting Employee Attrition)**, evaluated on **ROC AUC**.

## Key Findings
1. **IID Train/Test Split:** Adversarial validation achieves **0.49718 AUC**, confirming zero covariate shift between train (699,689 rows) and test (299,867 rows).
2. **Shallow Interaction Dominance:** Shallow trees (`num_leaves=3..4`, `max_depth=2..3`) outperform deep trees (`num_leaves=63`) by `+0.0012+` ROC AUC due to near-additive signal with synthetic label noise.
3. **Staircase Integer-Boundary Jumps:** Continuous 1–10 scores (`burnout_score`, `engagement_score`, `manager_support_score`, `work_life_balance_score`) exhibit sharp target-rate jumps at integer boundaries (`floor(x)`). Adding `OneHotEncoder(floor(x))` boosted Logistic Regression from `0.832208` → `0.835317` (`+0.003109`), and passing `floor(x)` as native categoricals boosted CatBoost GPU by `+0.000202` on Fold 0 (`0.836489`).
4. **Piecewise-Linear Trees (`linear_tree=True`) & GPU Optuna Tuning:** LightGBM `linear_tree=True` (`0.836403` OOF) and Optuna-tuned XGBoost CUDA (`0.836419` OOF) are our strongest single models.
5. **Cross-Family Logit-Space Stacking:** Combining 25 models across LightGBM, LightGBM `linear_tree`, XGBoost CUDA, CatBoost GPU, HistGB, Kaggle T4x2 `TabM`/`RealMLP`, and `staircase_lr` reaches **0.836645** 5-fold OOF ROC AUC (`0.83781` Public LB on v10).

## Repository Structure
- `src/` — Modular EDA, ablation, model training (CPU & CUDA GPU), and logit-stacking scripts
- `EXPERIMENT_REPORT.md` — Detailed living research log of hypotheses, ablations, CV, and LB scores
- `kaggle_attrition_pipeline.ipynb` — Self-contained local/Colab pipeline notebook
- `kaggle_gpu_realmlp_tabm.ipynb` — Dual-GPU T4 x2 Kaggle notebook for `RealMLP` & `TabM`
- `modal_train.py` — Modal cloud GPU training script

## Quickstart
```bash
pip install -r requirements.txt
# Place train.csv, test.csv, sample_submission.csv in data/
python src/eda_deep.py
python src/train_xgb_optuna.py
python src/train_lgb_linear_v2.py
python src/train_stair_lr.py
python src/ensemble.py
```
