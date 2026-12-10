"""Numerical checks of the distributional results used in the paper.

Writes output/checks.json:
  * quadrature pmf against the exact finite-sum pmf (Proposition 1),
  * closed-form mean/variance against Monte Carlo (Proposition 2),
  * the Jacobian condition behind identifiability (Proposition 3) on a dense grid,
  * analytic score against numerical differentiation.
"""
import os, sys, json
import numpy as np
from scipy import special
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from kbqr import KBQR, kw_b, kw_moment, kw_quantile, kb_pmf_exact, kb_moments

out = {}
# 1. pmf: quadrature vs exact finite sum
cases = [(5, .2, .8), (10, .05, .6), (20, .4, 3.), (30, .02, .5), (12, .9, .4), (25, .15, 2.2)]
errs = []
for m, mu, a in cases:
    b = kw_b(mu, a, .5)
    mod = KBQR(np.arange(m + 1), np.full(m + 1, m), np.ones((m + 1, 1)))
    pq = np.exp(mod.loglik_i(np.r_[special.logit(mu), np.log(a)]))
    pe = np.array([kb_pmf_exact(y, m, a, b) for y in range(m + 1)])
    errs.append(float(np.max(np.abs(pq - pe))))
out["pmf_max_abs_err"] = max(errs)

# 2. moments vs Monte Carlo
rng = np.random.default_rng(2026)
mc = []
for m, mu, a in [(100, .15, .9), (40, .05, 2.2), (75, .3, 4.)]:
    mean, var, rho = kb_moments(m, mu, a, .5)
    b = kw_b(mu, a, .5)
    P = kw_quantile(rng.uniform(size=1_000_000), a, b)
    Y = rng.binomial(m, P)
    mc.append({"m": m, "mu": mu, "a": a, "mean": mean, "mc_mean": float(Y.mean()),
               "var": var, "mc_var": float(Y.var()), "rho": rho, "median_P_mc": float(np.median(P))})
out["moments"] = mc


# 3. identifiability: sign of det d(pi1, pi2)/d(mu, log a)
def moms(mu, a, tau):
    b = kw_b(mu, a, tau)
    return np.array([kw_moment(1, a, b), kw_moment(2, a, b)])


grid = {}
for tau in (0.1, 0.25, 0.5, 0.75, 0.9):
    neg = tot = 0
    for mu in np.linspace(0.005, 0.995, 200):
        for la in np.linspace(np.log(0.05), np.log(50), 200):
            h = 1e-5; a = np.exp(la)
            Jmu = (moms(mu + h, a, tau) - moms(mu - h, a, tau)) / (2 * h)
            Ja = (moms(mu, np.exp(la + h), tau) - moms(mu, np.exp(la - h), tau)) / (2 * h)
            tot += 1; neg += (Jmu[0] * Ja[1] - Jmu[1] * Ja[0]) < 0
    grid[str(tau)] = [int(neg), int(tot)]
out["jacobian_det_negative"] = grid

# 4. analytic score vs numerical gradient
n = 60
X = np.column_stack([np.ones(n), rng.normal(size=n)]); Z = np.column_stack([np.ones(n), rng.binomial(1, .5, n)])
m_ = rng.integers(20, 200, n); th = np.array([-1.5, .6, np.log(1.3), .4])
y, _ = KBQR(np.zeros(n), m_, X, Z).simulate(rng, th)
mod = KBQR(y, m_, X, Z)
gn = np.array([(mod.negll(th + e) - mod.negll(th - e)) / 2e-6 for e in np.eye(4) * 1e-6])
out["score_max_abs_diff"] = float(np.max(np.abs(mod.grad(th) - gn)))

os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "output", "checks.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
