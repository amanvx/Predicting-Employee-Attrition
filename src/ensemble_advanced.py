import os
import glob
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import logit, expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression, RidgeClassifier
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
    names = list(models.keys())

    eps = 1e-6
    oof_probs = np.column_stack([models[n][0] for n in names])
    test_probs = np.column_stack([models[n][1] for n in names])
    oof_logits = np.column_stack([logit(np.clip(models[n][0], eps, 1 - eps)) for n in names])
    test_logits = np.column_stack([logit(np.clip(models[n][1], eps, 1 - eps)) for n in names])

    # 1. Nested OOF Logit LogisticRegression (C=0.1, C=1.0, C=10.0)
    for C in [0.05, 0.2, 1.0, 5.0]:
        meta_oof = np.zeros(len(y))
        meta_test = np.zeros(len(test))
        for fold in range(5):
            tr_idx, va_idx = folds != fold, folds == fold
            lr = LogisticRegression(C=C, max_iter=1000)
            lr.fit(oof_logits[tr_idx], y[tr_idx])
            meta_oof[va_idx] = lr.predict_proba(oof_logits[va_idx])[:, 1]
            meta_test += lr.predict_proba(test_logits)[:, 1] / 5.0
        print(f"Logit-LR (C={C:4.2f}) OOF AUC: {roc_auc_score(y, meta_oof):.6f}", flush=True)

    # 2. Positive-only Logistic Regression (non-negative weights on logits via scipy minimize on log-loss)
    from scipy.optimize import minimize
    nn_oof = np.zeros(len(y))
    nn_test = np.zeros(len(test))
    for fold in range(5):
        tr_idx, va_idx = folds != fold, folds == fold
        X_tr_f, y_tr_f = oof_logits[tr_idx], y[tr_idx]

        def bce_loss(params):
            w = params[:-1]
            b = params[-1]
            z = X_tr_f @ w + b
            # stable BCE
            return np.mean(np.logaddexp(0, z) - y_tr_f * z)

        w0 = np.zeros(len(names) + 1)
        w0[:-1] = 1.0 / len(names)
        bounds = [(0.0, None)] * len(names) + [(None, None)]
        res = minimize(bce_loss, w0, method="L-BFGS-B", bounds=bounds)
        w_opt, b_opt = res.x[:-1], res.x[-1]
        nn_oof[va_idx] = expit(oof_logits[va_idx] @ w_opt + b_opt)
        nn_test += expit(test_logits @ w_opt + b_opt) / 5.0
    print(f"Non-Negative Logit-BCE OOF AUC: {roc_auc_score(y, nn_oof):.6f}", flush=True)

    # 3. Shallow LightGBM Meta-Learner (num_leaves=2, additive calibration)
    lgb_oof = np.zeros(len(y))
    for fold in range(5):
        tr_idx, va_idx = folds != fold, folds == fold
        m = lgb.LGBMClassifier(
            objective="binary", metric="auc", n_estimators=500,
            learning_rate=0.03, num_leaves=2, min_child_samples=500,
            reg_lambda=50.0, n_jobs=-1, random_state=42, verbose=-1
        )
        m.fit(
            oof_logits[tr_idx], y[tr_idx],
            eval_set=[(oof_logits[va_idx], y[va_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        lgb_oof[va_idx] = m.predict_proba(oof_logits[va_idx])[:, 1]
    print(f"Meta-LGB (leaves=2) OOF AUC: {roc_auc_score(y, lgb_oof):.6f}", flush=True)


if __name__ == "__main__":
    main()
