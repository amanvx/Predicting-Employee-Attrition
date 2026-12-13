import json

def md_cell(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").split("\n")]
    }

def code_cell(code):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").split("\n")]
    }

cells = [
    md_cell("""# Kaggle Playground S6E12 — GPU RealMLP + TabM + CatBoost + XGBoost
Run this notebook on **Kaggle with GPU T4 x2 or P100** (30 hrs/week free, no card required).
It uses the exact same 5-fold Stratified CV (`seed=42`) so its predictions blend cleanly with our local models!"""),

    code_cell("!pip install -q pytabkit"),

    code_cell("""import os, time
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from pytabkit import RealMLP_TD_Classifier, TabM_D_Classifier

print("CUDA available:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

DATA_DIR = "/kaggle/input/playground-series-s6e12"
if not os.path.exists(f"{DATA_DIR}/train.csv"):
    import glob
    hits = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    DATA_DIR = os.path.dirname(hits[0])
print("Using DATA_DIR:", DATA_DIR)
train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")

y = (train["attrition"] == "Yes").astype(np.int64).values
feat_cols = [c for c in test.columns if c != "id"]
cat_cols = [c for c in feat_cols if train[c].dtype == "object" or str(train[c].dtype) == "str"]

for c in cat_cols:
    train[c] = train[c].astype(str)
    test[c] = test[c].astype(str)
train["uses_ai_tools_at_work"] = train["uses_ai_tools_at_work"].astype(np.int8)
test["uses_ai_tools_at_work"] = test["uses_ai_tools_at_work"].astype(np.int8)

X = train[feat_cols]
X_test = test[feat_cols]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = np.zeros(len(y), dtype=np.int8)
for fold, (_, va_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
    folds[va_idx] = fold"""),

    md_cell("## 1. 5-Fold RealMLP (`RealMLP_TD_Classifier`) on Kaggle GPU"),
    code_cell("""oof_realmlp = np.zeros(len(X))
test_realmlp = np.zeros(len(X_test))

for fold in range(5):
    tr_idx, va_idx = folds != fold, folds == fold
    model = RealMLP_TD_Classifier(
        device="cuda",
        random_state=42 + fold,
        n_epochs=64,
        val_metric_name="1-auc_ovo",
    )
    model.fit(X.iloc[tr_idx], y[tr_idx], X_val=X.iloc[va_idx], y_val=y[va_idx], cat_col_names=cat_cols)
    oof_realmlp[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
    test_realmlp += model.predict_proba(X_test)[:, 1] / 5.0
    print(f"RealMLP Fold {fold} AUC: {roc_auc_score(y[va_idx], oof_realmlp[va_idx]):.6f}")

print(f"RealMLP 5-Fold OOF AUC: {roc_auc_score(y, oof_realmlp):.6f}")
np.save("realmlp_oof.npy", oof_realmlp)
np.save("realmlp_test.npy", test_realmlp)
pd.DataFrame({"id": test["id"], "attrition": test_realmlp}).to_csv("sub_realmlp.csv", index=False)"""),

    md_cell("## 2. 5-Fold TabM (`TabM_D_Classifier`) on Kaggle GPU"),
    code_cell("""oof_tabm = np.zeros(len(X))
test_tabm = np.zeros(len(X_test))

for fold in range(5):
    tr_idx, va_idx = folds != fold, folds == fold
    model = TabM_D_Classifier(
        device="cuda",
        random_state=42 + fold,
        n_epochs=64,
        val_metric_name="1-auc_ovo",
    )
    model.fit(X.iloc[tr_idx], y[tr_idx], X_val=X.iloc[va_idx], y_val=y[va_idx], cat_col_names=cat_cols)
    oof_tabm[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
    test_tabm += model.predict_proba(X_test)[:, 1] / 5.0
    print(f"TabM Fold {fold} AUC: {roc_auc_score(y[va_idx], oof_tabm[va_idx]):.6f}")

print(f"TabM 5-Fold OOF AUC: {roc_auc_score(y, oof_tabm):.6f}")
np.save("tabm_oof.npy", oof_tabm)
np.save("tabm_test.npy", test_tabm)
pd.DataFrame({"id": test["id"], "attrition": test_tabm}).to_csv("sub_tabm.csv", index=False)"""),

    md_cell("## 3. Quick 50/50 Blend Check (RealMLP + TabM)"),
    code_cell("""from scipy.special import logit, expit
eps = 1e-6
blend_oof = expit(0.5 * logit(np.clip(oof_realmlp, eps, 1-eps)) + 0.5 * logit(np.clip(oof_tabm, eps, 1-eps)))
blend_test = expit(0.5 * logit(np.clip(test_realmlp, eps, 1-eps)) + 0.5 * logit(np.clip(test_tabm, eps, 1-eps)))
print(f"RealMLP + TabM 50/50 Logit Blend OOF AUC: {roc_auc_score(y, blend_oof):.6f}")
pd.DataFrame({"id": test["id"], "attrition": blend_test}).to_csv("sub_realmlp_tabm.csv", index=False)""")
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open("kaggle_gpu_realmlp_tabm.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)
print("Created kaggle_gpu_realmlp_tabm.ipynb")
