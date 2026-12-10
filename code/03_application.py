"""Application: zero-dose children (no vaccination, age 12-23 months), Nigeria's 36
states and the FCT, NDHS 2013, 2018 and 2023-24.

Writes output/app_*.csv|json and output/app_truth.json (truth for the simulation).
"""
import os, sys, json, itertools
import numpy as np, pandas as pd
from scipy import stats, special
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from kbqr import KBQR, KwQR, BinomialGLM, BetaBinomialReg, kw_b, kw_quantile
import importlib.util
spec = importlib.util.spec_from_file_location("prep", os.path.join(HERE, "00_data.py"))
prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)

OUT = os.path.join(ROOT, "output"); os.makedirs(OUT, exist_ok=True)
XCOLS = ["edu", "fac", "y18", "y24"]
NAMES = ["Intercept", "Education (10 pp)", "Facility delivery (10 pp)", "Round 2018", "Round 2023-24"]
R = {}


def X_of(d, cols=XCOLS):
    return np.column_stack([np.ones(len(d))] + [d[c].values for c in cols])


d = prep.build(2.0)
d.to_csv(os.path.join(ROOT, "data", "analysis.csv"), index=False)
X = X_of(d)
R["N"] = len(d); R["m_range"] = [int(d.m.min()), int(d.m.max())]; R["n_range"] = [int(d.vac_nu.min()), int(d.vac_nu.max())]
R["zeros"] = int((d.y == 0).sum()); R["p_range"] = [float(d.p_zd.min()), float(d.p_zd.max())]

# ---------------------------------------------------------------- covariate screening
cands = ["edu", "fac", "anc", "pool", "nomedia", "north"]
rows = []
for r in range(0, 4):
    for S in itertools.combinations(cands, r):
        f_ = KBQR(d.y, d.m, X_of(d, list(S) + ["y18", "y24"])).fit(hessian=False)
        rows.append(dict(covariates=" + ".join(S) or "(rounds only)", k=len(f_.theta),
                         loglik=f_.loglik, AIC=f_.aic, BIC=f_.bic))
pd.DataFrame(rows).sort_values("AIC").to_csv(os.path.join(OUT, "app_screening.csv"), index=False)

# ---------------------------------------------------------------- main fit (tau = 0.5)
M = KBQR(d.y, d.m, X, cluster=d.state.values).fit()
R["main"] = dict(theta=M.theta.tolist(), se=M.se.tolist(), se_robust=M.se_robust.tolist(),
                 loglik=M.loglik, aic=M.aic, bic=M.bic, a=float(np.exp(M.theta[-1])))
tab = pd.DataFrame({"param": NAMES + ["log a"], "est": M.theta, "se": M.se, "se_robust": M.se_robust})
tab["z_robust"] = tab.est / tab.se_robust
tab["p_robust"] = 2 * stats.norm.sf(np.abs(tab.z_robust))
tab["or"] = np.exp(tab.est)
tab["or_lo"] = np.exp(tab.est - 1.96 * tab.se_robust); tab["or_hi"] = np.exp(tab.est + 1.96 * tab.se_robust)
tab.to_csv(os.path.join(OUT, "app_main.csv"), index=False)
json.dump({"xcols": XCOLS, "beta": M.theta[:-1].tolist(), "log_a": float(M.theta[-1]), "tau": 0.5,
           "slope_idx": [1, 2]}, open(os.path.join(OUT, "app_truth.json"), "w"), indent=1)

# shape submodel: log a depends on the round, or on the northern zones
for lab, Z in [("round", np.column_stack([np.ones(len(d)), d.y18, d.y24])),
               ("north", np.column_stack([np.ones(len(d)), d.north]))]:
    Ms = KBQR(d.y, d.m, X, Z=Z, cluster=d.state.values).fit()
    lr = 2 * (Ms.loglik - M.loglik); dfree = Z.shape[1] - 1
    R[f"shape_{lab}"] = dict(lr=lr, df=dfree, p=float(stats.chi2.sf(lr, dfree)), aic=Ms.aic)

# ---------------------------------------------------------------- other quantile levels
qt = []
for tau in (0.25, 0.5, 0.75):
    Mt = KBQR(d.y, d.m, X, tau=tau, cluster=d.state.values).fit()
    qt.append(dict(tau=tau, loglik=Mt.loglik, aic=Mt.aic,
                   **{f"b{j}": Mt.theta[j] for j in range(len(Mt.theta))},
                   **{f"rse{j}": Mt.se_robust[j] for j in range(len(Mt.theta))}))
pd.DataFrame(qt).to_csv(os.path.join(OUT, "app_tau.csv"), index=False)

# ---------------------------------------------------------------- competitors
BB = BetaBinomialReg(d.y, d.m, X, cluster=d.state.values).fit()
GL = BinomialGLM(d.y, d.m, X, cluster=d.state.values).fit()
KW = KwQR(d.p_zd.values, X, cluster=d.state.values).fit()
comp = pd.DataFrame({
    "param": NAMES,
    "kbqr": M.theta[:5], "kbqr_rse": M.se_robust[:5],
    "kwqr": KW.theta[:5], "kwqr_rse": KW.se_robust[:5], "kwqr_se": KW.se[:5],
    "bb": BB.theta[:5], "bb_rse": BB.se_robust[:5],
    "glm": GL.theta[:5], "glm_se": GL.se[:5], "glm_rse": GL.se_robust[:5]})
comp.to_csv(os.path.join(OUT, "app_compare.csv"), index=False)
R["aic"] = dict(kbqr=M.aic, bb=BB.aic, glm=GL.aic)
R["loglik"] = dict(kbqr=M.loglik, bb=BB.loglik, glm=GL.loglik)
R["kwqr_a"] = float(np.exp(KW.theta[-1])); R["bb_phi"] = float(np.exp(BB.theta[-1]))

# ---------------------------------------------------------------- diagnostics
# randomised quantile residuals: Shapiro-Wilk p over 200 randomisations
pvals, Ws = [], []
for s in range(200):
    rq = M.quantile_residuals(seed=s)
    w, p = stats.shapiro(rq); pvals.append(p); Ws.append(w)
rq0 = M.quantile_residuals(seed=0)
R["rqr_shapiro_p_median"] = float(np.median(pvals)); R["rqr_shapiro_p_share_lt05"] = float(np.mean(np.array(pvals) < 0.05))
R["rqr_mean"] = float(rq0.mean()); R["rqr_sd"] = float(rq0.std(ddof=1))
pd.DataFrame({"state": d.state, "year": d.year, "rqr": rq0}).to_csv(os.path.join(OUT, "app_resid.csv"), index=False)

# half-normal envelope by parametric bootstrap (refits)
rng = np.random.default_rng(7)
B_env = 99
absr = np.sort(np.abs(rq0)); env = []
for b in range(B_env):
    yb, _ = M.simulate(rng)
    Mb = KBQR(yb, d.m, X).fit(start=M.theta, hessian=False)
    env.append(np.sort(np.abs(Mb.quantile_residuals(seed=b))))
env = np.array(env)
hn = pd.DataFrame({"theor": stats.norm.ppf((np.arange(1, len(absr) + 1) + len(absr) - 0.125) / (2 * len(absr) + 0.5)),
                   "obs": absr, "lo": env.min(0), "med": np.median(env, 0), "hi": env.max(0)})
hn.to_csv(os.path.join(OUT, "app_halfnormal.csv"), index=False)
R["halfnormal_outside"] = int(((hn.obs < hn.lo) | (hn.obs > hn.hi)).sum())

# goodness of fit: Pearson statistic vs its parametric-bootstrap reference
def pearson(model, th, y):
    _, _, mu, a, b = model._unpack(th)
    from kbqr import kw_moment
    e1 = kw_moment(1, a, b); e2 = kw_moment(2, a, b)
    mean = model.m * e1; var = model.m * e1 * (1 - e1) + model.m * (model.m - 1) * (e2 - e1 ** 2)
    return float(np.sum((y - mean) ** 2 / var))
X2 = pearson(M, M.theta, d.y.values)
X2b = []
rng = np.random.default_rng(11)
for b in range(199):
    yb, _ = M.simulate(rng)
    Mb = KBQR(yb, d.m, X).fit(start=M.theta, hessian=False)
    X2b.append(pearson(Mb, Mb.theta, yb))
R["pearson"] = X2; R["pearson_boot_p"] = float((1 + np.sum(np.array(X2b) >= X2)) / (1 + len(X2b)))

# spatial dependence of the residuals: Moran's I within each round
import re
txt = "\n".join(l for l in open(os.path.join(ROOT, "data", "raw", "nga_adm1_adjacency_codab.txt")).read().split("\n")
                if not l.startswith("#"))
NAME = r"[A-Z][A-Za-z]*(?: [A-Z][A-Za-z]*)*"
pairs = re.findall(rf"({NAME})-({NAME}):(\d+)", txt)
states = sorted(d.state.unique())
idx = {s: i for i, s in enumerate(states)}
ren = lambda s: "FCT Abuja" if s == "Federal Capital Territory" else s
A = np.zeros((len(states), len(states)))
for s1, s2, cnt in pairs:
    if int(cnt) >= 3:                       # same rule as the source file: >= 3 shared vertices
        A[idx[ren(s1)], idx[ren(s2)]] = A[idx[ren(s2)], idx[ren(s1)]] = 1


def moran(z, A):
    z = z - z.mean(); n = len(z); S0 = A.sum()
    I = n / S0 * (z @ A @ z) / (z @ z)
    S1 = 0.5 * ((A + A.T) ** 2).sum(); S2 = ((A.sum(0) + A.sum(1)) ** 2).sum()
    EI = -1 / (n - 1); VI = (n * n * S1 - n * S2 + 3 * S0 ** 2) / ((n * n - 1) * S0 ** 2) - EI ** 2
    zz = (I - EI) / np.sqrt(VI)
    return float(I), float(2 * stats.norm.sf(abs(zz)))


R["moran"] = {}
for yr in (2013, 2018, 2024):
    sub = d.year == yr
    z = pd.Series(rq0[sub.values], index=d.state[sub]).reindex(states).values
    R["moran"][str(yr)] = moran(z, A)
R["n_adjacent_pairs"] = int(A.sum() / 2)

# leave-one-state-out influence on the slopes
loo = []
for s in states:
    keep = (d.state != s).values
    Ml = KBQR(d.y[keep], d.m[keep], X[keep]).fit(start=M.theta, hessian=False)
    loo.append(dict(state=s, edu=Ml.theta[1], fac=Ml.theta[2], y24=Ml.theta[4], loga=Ml.theta[5]))
loo = pd.DataFrame(loo); loo.to_csv(os.path.join(OUT, "app_loo.csv"), index=False)
R["loo_range"] = {c: [float(loo[c].min()), float(loo[c].max()), loo.state[loo[c].idxmin()], loo.state[loo[c].idxmax()]]
                  for c in ["edu", "fac", "y24"]}

# ---------------------------------------------------------------- design-effect sensitivity
sens = []
for deff in (1.0, 1.5, 2.0, 2.5, 3.0):
    dd = prep.build(deff)
    Ms = KBQR(dd.y, dd.m, X_of(dd), cluster=dd.state.values).fit()
    sens.append(dict(deff=deff, edu=Ms.theta[1], edu_rse=Ms.se_robust[1], fac=Ms.theta[2], fac_rse=Ms.se_robust[2],
                     y24=Ms.theta[4], a=float(np.exp(Ms.theta[-1]))))
pd.DataFrame(sens).to_csv(os.path.join(OUT, "app_deff.csv"), index=False)

# ---------------------------------------------------------------- latent proportions
pm, pq = M.posterior()
lq = M.latent_quantiles(probs=(0.1, 0.5, 0.9))
est = pd.DataFrame({"state": d.state, "year": d.year, "n": d.vac_nu, "m": d.m, "y": d.y,
                    "direct": 100 * d.p_zd, "post_mean": 100 * pm, "post_lo": 100 * pq[:, 0], "post_hi": 100 * pq[:, 1],
                    "fit_q10": 100 * lq[:, 0], "fit_median": 100 * lq[:, 1], "fit_q90": 100 * lq[:, 2]})
# direct 95% interval (Wilson, effective sample size) for comparison of widths
z = 1.959964
ph = d.p_zd.values; mm = d.m.values
cen = (ph + z * z / (2 * mm)) / (1 + z * z / mm); hw = z * np.sqrt(ph * (1 - ph) / mm + z * z / (4 * mm * mm)) / (1 + z * z / mm)
est["dir_lo"], est["dir_hi"] = 100 * (cen - hw), 100 * (cen + hw)
est.to_csv(os.path.join(OUT, "app_estimates.csv"), index=False)
e24 = est[est.year == 2024]
R["width_ratio_median_2024"] = float(np.median((e24.post_hi - e24.post_lo) / (e24.dir_hi - e24.dir_lo)))
R["max_shift_2024"] = float(np.max(np.abs(e24.post_mean - e24.direct)))
R["max_shift_state_2024"] = e24.state.values[np.argmax(np.abs(e24.post_mean - e24.direct))]
R["ekiti2013"] = est[(est.state == "Ekiti") & (est.year == 2013)][["direct", "post_mean", "post_lo", "post_hi"]].iloc[0].to_dict()
# population-free national summary: median of the fitted latent medians by round
R["median_fitted_by_round"] = est.groupby("year").fit_median.median().to_dict()
R["median_direct_by_round"] = est.groupby("year").direct.median().to_dict()

json.dump(R, open(os.path.join(OUT, "app_results.json"), "w"), indent=1, default=float)
print(json.dumps({k: R[k] for k in ["main", "aic", "shape_round", "shape_north", "rqr_shapiro_p_median", "halfnormal_outside",
                                    "pearson", "pearson_boot_p", "moran", "loo_range", "width_ratio_median_2024", "ekiti2013"]},
                 indent=1, default=float))
print(tab.round(4).to_string(index=False))
print(pd.DataFrame(qt).round(4).to_string(index=False))
print(comp.round(4).to_string(index=False))
print(pd.DataFrame(sens).round(4).to_string(index=False))
