import os
import glob
import numpy as np
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from utils import load_raw, get_folds, OOF_DIR

_, _, y = load_raw()
folds = get_folds(y)

oof_files = sorted(glob.glob(os.path.join(OOF_DIR, "*_oof.npy")))
names = [os.path.basename(f).replace("_oof.npy", "") for f in oof_files if os.path.exists(f.replace("_oof.npy", "_test.npy"))]

eps = 1e-6
X_all = np.column_stack([logit(np.clip(np.load(os.path.join(OOF_DIR, f"{n}_oof.npy")), eps, 1 - eps)) for n in names])

def eval_subset(idxs, C=0.05):
    X_sub = X_all[:, idxs]
    oof = np.zeros(len(y))
    for fold in range(5):
        tr, va = folds != fold, folds == fold
        lr = LogisticRegression(C=C, max_iter=500)
        lr.fit(X_sub[tr], y[tr])
        oof[va] = lr.predict_proba(X_sub[va])[:, 1]
    return roc_auc_score(y, oof)

all_idxs = list(range(len(names)))
print(f"All {len(names)} models (C=0.05): {eval_subset(all_idxs, 0.05):.6f}")

# Prune weak baselines (< 0.8350 standalone, except tabm_kaggle & staircase_poly2_lr)
for thresh in [0.8330, 0.8350, 0.8355, 0.8360]:
    keep = [i for i, n in enumerate(names) if roc_auc_score(y, 1/(1+np.exp(-X_all[:, i]))) >= thresh or n == "tabm_kaggle"]
    print(f"Keep >= {thresh:.4f} (+tabm_kaggle) [{len(keep):2d} models]: {eval_subset(keep, 0.05):.6f}")

for C in [0.005, 0.01, 0.02, 0.05, 0.1]:
    print(f"All {len(names)} models (C={C:5.3f}): {eval_subset(all_idxs, C):.6f}")
