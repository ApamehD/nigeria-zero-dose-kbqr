"""Spatial sensitivity check: does a northern-zone indicator absorb the residual
spatial correlation found in 2023-24, and does it change the slopes?

Writes output/app_spatial.json
"""
import os, sys, json, re
import numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from kbqr import KBQR

d = pd.read_csv(os.path.join(ROOT, "data", "analysis.csv"))
states = sorted(d.state.unique()); idx = {s: i for i, s in enumerate(states)}
txt = "\n".join(l for l in open(os.path.join(ROOT, "data", "raw", "nga_adm1_adjacency_codab.txt")).read().split("\n")
                if not l.startswith("#"))
NAME = r"[A-Z][A-Za-z]*(?: [A-Z][A-Za-z]*)*"
ren = lambda s: "FCT Abuja" if s == "Federal Capital Territory" else s
A = np.zeros((len(states), len(states)))
for s1, s2, cnt in re.findall(rf"({NAME})-({NAME}):(\d+)", txt):
    if int(cnt) >= 3:
        A[idx[ren(s1)], idx[ren(s2)]] = A[idx[ren(s2)], idx[ren(s1)]] = 1


def moran(z):
    z = z - z.mean(); n = len(z); S0 = A.sum()
    I = n / S0 * (z @ A @ z) / (z @ z)
    S1 = 0.5 * ((A + A.T) ** 2).sum(); S2 = ((A.sum(0) + A.sum(1)) ** 2).sum()
    EI = -1 / (n - 1); VI = (n * n * S1 - n * S2 + 3 * S0 ** 2) / ((n * n - 1) * S0 ** 2) - EI ** 2
    return float(I), float(2 * stats.norm.sf(abs((I - EI) / np.sqrt(VI))))


def morans(M, nseed=200):
    """Moran's I per round, averaged over randomisations of the residuals."""
    out = {}
    for yr in (2013, 2018, 2024):
        sub = (d.year == yr).values
        res = []
        for s in range(nseed):
            r = pd.Series(M.quantile_residuals(seed=s)[sub], index=d.state[sub]).reindex(states).values
            res.append(moran(r))
        res = np.array(res)
        out[str(yr)] = dict(I_seed0=res[0, 0], p_seed0=res[0, 1], I_median=float(np.median(res[:, 0])),
                            p_median=float(np.median(res[:, 1])), share_p_lt05=float(np.mean(res[:, 1] < 0.05)))
    return out


R = {}
for lab, cols in (("main", ["edu", "fac", "y18", "y24"]), ("north", ["edu", "fac", "north", "y18", "y24"])):
    X = np.column_stack([np.ones(len(d))] + [d[c].values for c in cols])
    M = KBQR(d.y, d.m, X, cluster=d.state.values).fit()
    R[lab] = dict(cols=cols, theta=M.theta.tolist(), se_robust=M.se_robust.tolist(), aic=M.aic, moran=morans(M))
json.dump(R, open(os.path.join(ROOT, "output", "app_spatial.json"), "w"), indent=1)
for lab in R:
    print(lab, np.round(R[lab]["theta"], 3), "AIC", round(R[lab]["aic"], 2))
    for yr, v in R[lab]["moran"].items():
        print("  ", yr, {k: round(x, 3) for k, x in v.items()})
