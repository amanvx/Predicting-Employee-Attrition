"""Paired AUC differences conditional on the saved out-of-fold scores."""
import numpy as np
import pandas as pd
from package_v38 import OUT, changes


def contributions(scores, labels):
    pos, neg = scores[labels == 1], scores[labels == 0]
    def below(x, values):
        v = np.sort(values)
        return (v.searchsorted(x, "left") + v.searchsorted(x, "right")) / (2.*len(v))
    return below(pos, neg), 1.-below(neg, pos)


def paired(y, before, after):
    a, b = contributions(before, y)
    c, d = contributions(after, y)
    delta = (c-a).mean()
    se = np.sqrt(np.var(c-a, ddof=1)/len(a) + np.var(d-b, ddof=1)/len(b))
    return dict(auc_delta=delta, conditional_se=se, low=delta-1.96*se, high=delta+1.96*se)


if __name__ == "__main__":
    with np.load(OUT/"specialists.npz") as a, np.load(OUT/"models.npz") as m:
        y = a["y"]
        n = len(y)
        old, new = m["v37"][:n], m["joint"][:n]
        ten, x = a["enriched"][:n], a["x"][:n]
    proxy = .8*(.75*x[:,1]+.25*x[:,0]) + .2*(.7*x[:,3]+.3*x[:,8])
    ref, shifts = changes(proxy,(new-.2*ten)/.8,ten)
    rows = {"validated_vs_v37":paired(y,old,new)}
    for name, shift in shifts.items():
        rows[name+"_vs_proxy"] = paired(y,ref,ref+shift)
    frame = pd.DataFrame(rows).T
    print(frame.to_string(float_format=lambda x:f"{x:.9f}"))
    frame.to_csv(OUT/"paired.csv")
