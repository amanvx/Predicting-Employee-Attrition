# Kaggle Playground Series S6E12 — Predicting Employee Attrition

**[Explore the interactive study](https://amanvx.github.io/Predicting-Employee-Attrition/)** · **[Read the four-page research paper (PDF)](docs/attrition-study.pdf)**

Follow the models from v1 to v44 across 999,556 synthetic employee records. [Compare burnout and engagement](https://amanvx.github.io/Predicting-Employee-Attrition/#data), [trace the validation gains](https://amanvx.github.io/Predicting-Employee-Attrition/#models), or [change the ranking cutoff](https://amanvx.github.io/Predicting-Employee-Attrition/#review) to see how many departures the model captures.

## Results through v44

[Experiment notes](V44.md) · [v32 Kaggle notebook](notebooks/04_S6E12_v32.ipynb) · [Competition](https://www.kaggle.com/competitions/playground-series-s6e12)

The strongest local result is **0.837968 ROC AUC** on held-out training predictions. The best public score, **0.84514**, came from a separate experiment using a public notebook that incorporated leaderboard feedback. It has no comparable validation estimate and may overfit the public subset.

| Experiment | Main result | Public ROC AUC |
| --- | --- | ---: |
| [v32](V32.md) | Portable token model and stacking notebook | 0.83893 for the local stack |
| [v33–35](V35.md) · [v36–37](V37.md) · [v38](V38.md) | Separate validated and leaderboard-adjusted ensembles | 0.84509 for v35 public |
| [v39](V39.md) | Residual ranking on a public notebook | 0.84514 |
| [v40](V40.md) · [v41](V41.md) | Masked features and a two-order Transformer | 0.84513 for both public variants |
| [v42](V42.md) · [v43](V43.md) | Source transfer and pairwise ranking | 0.83892 for both |
| [v44](V44.md) | Interactions between decimal digits in the original HR records | 0.83893 |

For a first run, start with the [v32 reproduction guide](V32.md). Later experiments build on cached model predictions. The repository excludes datasets, prediction archives and submission files. The sections below describe the initial pipeline.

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
