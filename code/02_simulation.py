"""Monte Carlo study of KBQR built on the application's design.

Truth = KBQR fit to the zero-dose data (output/app_truth.json), real covariates
and real effective sample sizes. Scenarios:
  A  as observed (m_i = n_i / 2)
  B  smaller samples (m_i = n_i / 4)
  C  larger samples (m_i = 2 n_i)
  D  misspecified latent law: logit P_i ~ N(x_i' beta, s^2), same median, s matched
     to the spread of the fitted Kumaraswamy at the median covariate profile
  E  one survey round only (2024, N = 37)
Methods: KBQR (proposed), KwQR on the observed proportion (Smithson-Verkuilen
squeeze), binomial logistic GLM on the effective counts, beta-binomial mean
regression (BB, used for prediction of the latent proportions only).
Usage: python 02_simulation.py [R] [ncores]
"""
import sys, os, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from kbqr import KBQR, KwQR, BinomialGLM, BetaBinomialReg, kw_b, kw_quantile
from scipy import special

T = json.load(open(os.path.join(ROOT, "output", "app_truth.json")))
D = pd.read_csv(os.path.join(ROOT, "data", "analysis.csv"))
COLS = T["xcols"]
BETA, LOGA, TAU = np.array(T["beta"]), T["log_a"], T["tau"]
SLOPES = T["slope_idx"]


# Scenario E has one round, so the round indicators drop out and the intercept
# absorbs the 2023-24 effect.
BETA_E = np.r_[BETA[0] + BETA[COLS.index("y24") + 1], BETA[1], BETA[2]]


def design(scen):
    d = D if scen != "E" else D[D.year == 2024].reset_index(drop=True)
    cols = COLS if scen != "E" else [c for c in COLS if c not in ("y18", "y24")]
    X = np.column_stack([np.ones(len(d))] + [d[c].values for c in cols])
    n = d.vac_nu.values
    m = {"A": n / 2, "B": n / 4, "C": 2 * n, "D": n / 2, "E": n / 2}[scen]
    return X, np.maximum(np.round(m), 2).astype(int), d.state.values


def logit_normal_sd():
    """sd of a logit-normal whose central 80% spread on the logit scale matches
    the fitted Kumaraswamy at the mean covariate profile."""
    X, _, _ = design("A")
    mu = special.expit(X.mean(0) @ BETA)
    a = np.exp(LOGA); b = kw_b(mu, a, TAU)
    q = special.logit(kw_quantile(np.array([0.1, 0.9]), a, b))
    return (q[1] - q[0]) / (2 * 1.2815515655446004)


SD_LN = logit_normal_sd()


def one_rep(args):
    scen, r = args
    rng = np.random.default_rng(1000 * ord(scen) + r)
    X, m, cl = design(scen)
    eta = X @ (BETA if scen != "E" else BETA_E)
    if scen == "D":
        P = special.expit(eta + SD_LN * rng.standard_normal(len(eta)))
    else:
        mu = special.expit(eta); a = np.exp(LOGA)
        P = kw_quantile(rng.uniform(size=len(eta)), a, kw_b(mu, a, TAU))
    y = rng.binomial(m, P)
    out = {"scen": scen, "rep": r}
    try:
        f = KBQR(y, m, X, tau=TAU, cluster=cl if scen != "E" else None).fit()
        out["kb_est"] = f.theta.tolist(); out["kb_se"] = f.se.tolist(); out["kb_rse"] = f.se_robust.tolist()
        pm, _ = f.posterior()
        out["kb_pred_rmse"] = float(np.sqrt(np.mean((pm - P) ** 2)))
    except Exception as e:
        out["kb_err"] = str(e)
    try:
        g = KwQR(y / m, X, tau=TAU, cluster=cl if scen != "E" else None).fit()
        out["kw_est"] = g.theta.tolist(); out["kw_se"] = g.se.tolist(); out["kw_rse"] = g.se_robust.tolist()
    except Exception as e:
        out["kw_err"] = str(e)
    try:
        h = BinomialGLM(y, m, X, cluster=cl if scen != "E" else None).fit()
        out["gl_est"] = h.theta.tolist(); out["gl_se"] = h.se.tolist(); out["gl_rse"] = h.se_robust.tolist()
    except Exception as e:
        out["gl_err"] = str(e)
    try:
        bb = BetaBinomialReg(y, m, X).fit()
        out["bb_pred_rmse"] = float(np.sqrt(np.mean((bb.posterior_mean() - P) ** 2)))
    except Exception as e:
        out["bb_err"] = str(e)
    out["dir_pred_rmse"] = float(np.sqrt(np.mean((y / m - P) ** 2)))
    return out


if __name__ == "__main__":
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    nc = int(sys.argv[2]) if len(sys.argv) > 2 else max(1, os.cpu_count() - 1)
    scens = sys.argv[3] if len(sys.argv) > 3 else "ABCDE"   # a subset re-runs only those and merges
    os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)
    jobs = [(s, r) for s in scens for r in range(R)]
    t0 = time.time()
    res = []
    with Pool(nc) as pool:
        for i, o in enumerate(pool.imap_unordered(one_rep, jobs, chunksize=4)):
            res.append(o)
            if (i + 1) % 250 == 0:
                print(f"{i + 1}/{len(jobs)} done, {time.time() - t0:.0f}s", flush=True)
    fn = os.path.join(ROOT, "output", "sim_raw.json")
    if scens != "ABCDE" and os.path.exists(fn):
        old = json.load(open(fn))
        res = [o for o in old["reps"] if o["scen"] not in scens] + res
    res.sort(key=lambda o: (o["scen"], o["rep"]))
    json.dump({"R": R, "sd_logitnormal": SD_LN, "truth": T, "truth_E": BETA_E.tolist(), "reps": res},
              open(fn, "w"))
    print("finished", time.time() - t0)
