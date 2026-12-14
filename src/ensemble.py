import os
import glob
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from utils import load_raw, get_folds, SUB_DIR, OOF_DIR


def load_all_models():
    oof_files = sorted(glob.glob(os.path.join(OOF_DIR, "*_oof.npy")))
    models = {}
    for f in oof_files:
        name = os.path.basename(f).replace("_oof.npy", "")
        te_f = os.path.join(OOF_DIR, f"{name}_test.npy")
        if os.path.exists(te_f):
            models[name] = (np.load(f), np.load(te_f))
    return models


def main():
    _, test, y = load_raw()
    folds = get_folds(y)
    models = load_all_models()

    if not models:
        print("No OOF models found.")
        return

    names = list(models.keys())
    print("=== Individual 5-Fold OOF ROC AUC ===")
    for n in names:
        auc = roc_auc_score(y, models[n][0])
        print(f"  {n:25s}: {auc:.6f}")

    # Stack OOF & Test in logit space
    eps = 1e-6
    oof_logits = np.column_stack([logit(np.clip(models[n][0], eps, 1 - eps)) for n in names])
    test_logits = np.column_stack([logit(np.clip(models[n][1], eps, 1 - eps)) for n in names])

    oof_probs = np.column_stack([models[n][0] for n in names])
    test_probs = np.column_stack([models[n][1] for n in names])

    # 1. Equal-weight probability average
    eq_prob_auc = roc_auc_score(y, oof_probs.mean(axis=1))
    print(f"\nEqual-weight prob mean : {eq_prob_auc:.6f}")

    # 2. Equal-weight logit average
    eq_logit_auc = roc_auc_score(y, expit(oof_logits.mean(axis=1)))
    print(f"Equal-weight logit mean: {eq_logit_auc:.6f}")

    # 3. Nested OOF Logistic Regression meta-learner in logit space
    meta_oof = np.zeros(len(y), dtype=np.float64)
    meta_test = np.zeros(len(test), dtype=np.float64)
    coefs = np.zeros(len(names), dtype=np.float64)

    for fold in range(5):
        tr_idx = folds != fold
        va_idx = folds == fold
        lr = LogisticRegression(C=0.01, max_iter=1000)
        lr.fit(oof_logits[tr_idx], y[tr_idx])
        meta_oof[va_idx] = lr.predict_proba(oof_logits[va_idx])[:, 1]
        meta_test += lr.predict_proba(test_logits)[:, 1] / 5.0
        coefs += lr.coef_[0] / 5.0

    meta_auc = roc_auc_score(y, meta_oof)
    print(f"\nNested OOF Logit-Stacking AUC: {meta_auc:.6f}")
    print("Meta-learner average coefficients:")
    for n, c in zip(names, coefs):
        print(f"  {n:25s}: {c:+.4f}")

    # Save best ensemble submission
    best_test = meta_test
    best_name = "ensemble_meta_logit"
    best_auc = meta_auc

    sub_path = os.path.join(SUB_DIR, "final_submission.csv")
    sub = pd.DataFrame({"id": test["id"].values, "attrition": np.clip(best_test, 0.0, 1.0)})
    sub.to_csv(sub_path, index=False)
    print(f"\nSaved best ensemble ({best_name}, OOF AUC={best_auc:.6f}) -> {sub_path}")


if __name__ == "__main__":
    main()
