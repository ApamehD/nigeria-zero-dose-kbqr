"""Kumaraswamy-binomial quantile regression (KBQR).

Model
-----
    Y_i | P_i ~ Binomial(m_i, P_i),
    P_i ~ Kumaraswamy(a_i, b_i),   F(p) = 1 - (1 - p^a)^b,
    tau-quantile of P_i:  mu_i = expit(x_i' beta),  a_i = exp(z_i' gamma),
    so that b_i = log(1 - tau) / log(1 - mu_i^{a_i}).

Because quantiles commute with monotone maps, the tau-quantile of logit(P_i)
equals x_i' beta exactly.

The marginal probability of Y_i = y is computed on a fixed grid in
t = logit(p) with the trapezoidal rule (the integrand is smooth and decays
exponentially in t), and the score is the posterior expectation of the
complete-data score (Fisher's identity), evaluated on the same grid.
"""
import numpy as np
from scipy import optimize, special, stats

def _grid():
    """Graded grid on the logit scale: fine where binomial kernels peak,
    coarser in the far tails, where the integrand is a smooth exponential."""
    seg = [np.arange(-400.0, -60.0, 0.5), np.arange(-60.0, -15.0, 0.1),
           np.arange(-15.0, 15.0, 0.02), np.arange(15.0, 60.0, 0.1),
           np.arange(60.0, 400.0 + 0.25, 0.5)]
    t = np.unique(np.round(np.concatenate(seg), 10))
    w = np.zeros_like(t)
    d = np.diff(t)
    w[:-1] += d / 2
    w[1:] += d / 2
    return t, np.log(w)


TGRID, LOGW = _grid()                      # trapezoid nodes and log weights
P_GRID = special.expit(TGRID)
LOGP = -np.logaddexp(0.0, -TGRID)          # log p
LOG1MP = -np.logaddexp(0.0, TGRID)         # log (1 - p)
LOGJAC = LOGP + LOG1MP                     # dp/dt = p (1 - p)


# ------------------------------------------------------------------ Kumaraswamy
def kw_b(mu, a, tau):
    """Second Kumaraswamy shape from the tau-quantile mu and first shape a."""
    return np.log1p(-tau) / np.log1p(-mu ** a)


def kw_quantile(u, a, b):
    return (1.0 - (1.0 - u) ** (1.0 / b)) ** (1.0 / a)


def kw_moment(r, a, b):
    """E[P^r] = b B(1 + r/a, b)."""
    return np.exp(np.log(b) + special.betaln(1.0 + r / a, b))


def kw_logpdf_t(a, b):
    """log density of t = logit(P) on the grid; a, b arrays of shape (n, 1)."""
    log1mpa = np.log(-np.expm1(a * LOGP))                  # log(1 - p^a), stable near p = 1
    return np.log(a) + np.log(b) + a * LOGP + (b - 1.0) * log1mpa + LOG1MP


def kb_pmf_exact(y, m, a, b):
    """Finite-sum pmf (exact; use only for small m, the sum alternates)."""
    k = np.arange(0, m - y + 1)
    terms = special.comb(m - y, k) * (-1.0) ** k * kw_moment(y + k, a, b)
    return special.comb(m, y) * terms.sum()


def kb_moments(m, mu, a, tau):
    """Mean, variance and intra-class correlation of Y (closed form)."""
    b = kw_b(mu, a, tau)
    e1, e2 = kw_moment(1, a, b), kw_moment(2, a, b)
    vp = e2 - e1 ** 2
    rho = vp / (e1 * (1 - e1))
    return m * e1, m * e1 * (1 - e1) * (1 + (m - 1) * rho), rho


# ------------------------------------------------------------------ the model
class KBQR:
    def __init__(self, y, m, X, Z=None, tau=0.5, cluster=None):
        self.y = np.asarray(y, float)
        self.m = np.asarray(m, float)
        self.X = np.asarray(X, float)
        self.Z = np.ones((len(self.y), 1)) if Z is None else np.asarray(Z, float)
        self.tau = tau
        self.cluster = cluster
        self.k, self.q = self.X.shape[1], self.Z.shape[1]
        self.logC = (special.gammaln(self.m + 1) - special.gammaln(self.y + 1)
                     - special.gammaln(self.m - self.y + 1))
        self.logkern = (self.y[:, None] * LOGP + (self.m - self.y)[:, None] * LOG1MP
                        + self.logC[:, None])

    # parameters -> (mu, a, b)
    def _unpack(self, th):
        beta, gam = th[:self.k], th[self.k:]
        eta = self.X @ beta
        mu = special.expit(eta)
        a = np.exp(np.clip(self.Z @ gam, -6, 6))
        b = kw_b(mu, a, self.tau)
        return beta, gam, mu, a, b

    def _post(self, th):
        """log marginal pmf of each y_i and normalised posterior weights on the grid."""
        _, _, mu, a, b = self._unpack(th)
        lw = self.logkern + kw_logpdf_t(a[:, None], b[:, None]) + LOGW
        lse = special.logsumexp(lw, axis=1)
        return lse, np.exp(lw - lse[:, None]), mu, a, b

    def loglik_i(self, th):
        return self._post(th)[0]

    def negll(self, th):
        v = -self.loglik_i(th).sum()
        return v if np.isfinite(v) else 1e300

    def score_i(self, th):
        """Per-observation score: posterior mean of the complete-data score."""
        _, w, mu, a, b = self._post(th)
        A, B = a[:, None], b[:, None]
        one_m_pa = -np.expm1(A * LOGP)                      # 1 - p^a, stable near p = 1
        dl_db = 1.0 / B + np.log(one_m_pa)
        dl_da = 1.0 / A + LOGP - (B - 1.0) * np.exp(A * LOGP) * LOGP / one_m_pa
        Edb = (w * dl_db).sum(1)
        Eda = (w * dl_da).sum(1)
        c = np.log1p(-self.tau)
        L = np.log1p(-mu ** a)
        db_dmu = c * a * mu ** (a - 1.0) / (L ** 2 * (1.0 - mu ** a))
        db_da = c * mu ** a * np.log(mu) / (L ** 2 * (1.0 - mu ** a))
        s_beta = (Edb * db_dmu * mu * (1 - mu))[:, None] * self.X
        s_gam = (a * (Eda + Edb * db_da))[:, None] * self.Z
        return np.hstack([s_beta, s_gam])

    def grad(self, th):
        return -self.score_i(th).sum(0)

    def start(self):
        ph = np.clip((self.y + 0.5) / (self.m + 1.0), 1e-4, 1 - 1e-4)
        beta0 = np.linalg.lstsq(self.X, special.logit(ph), rcond=None)[0]
        gam0 = np.zeros(self.q)
        gam0[0] = np.log(2.0)
        return np.concatenate([beta0, gam0])

    def fit(self, start=None, hessian=True):
        th0 = self.start() if start is None else np.asarray(start, float)
        best = None
        for s in (th0, th0 + np.r_[np.zeros(self.k), -0.7 * np.ones(self.q)],
                  th0 + np.r_[np.zeros(self.k), 0.7 * np.ones(self.q)]):
            r = optimize.minimize(self.negll, s, jac=self.grad, method="BFGS",
                                  options={"gtol": 1e-7, "maxiter": 500})
            if best is None or r.fun < best.fun - 1e-9:
                best = r
            if r.success and np.max(np.abs(self.grad(r.x))) < 1e-3:
                break
        self.opt, self.theta = best, best.x
        self.loglik = -best.fun
        self.npar = len(best.x)
        self.aic = 2 * best.fun + 2 * self.npar
        self.bic = 2 * best.fun + self.npar * np.log(len(self.y))
        if hessian:
            self._inference()
        return self

    def _inference(self):
        th, eps = self.theta, 1e-5
        Hm = np.zeros((len(th), len(th)))
        for j in range(len(th)):
            e = np.zeros(len(th)); e[j] = eps
            Hm[:, j] = (self.grad(th + e) - self.grad(th - e)) / (2 * eps)
        Hm = 0.5 * (Hm + Hm.T)
        self.hess = Hm
        self.cov = np.linalg.inv(Hm)
        S = self.score_i(th)
        if self.cluster is not None:
            g = np.asarray(self.cluster)
            S = np.vstack([S[g == c].sum(0) for c in np.unique(g)])
            G = len(np.unique(g))
            adj = G / (G - 1.0)
        else:
            adj = len(self.y) / (len(self.y) - 1.0)
        Bm = adj * S.T @ S
        self.cov_robust = self.cov @ Bm @ self.cov
        self.se = np.sqrt(np.diag(self.cov))
        self.se_robust = np.sqrt(np.diag(self.cov_robust))

    # ------------------------------------------------------------ predictions
    def latent_quantiles(self, th=None, probs=(0.1, 0.5, 0.9)):
        th = self.theta if th is None else th
        _, _, mu, a, b = self._unpack(th)
        return np.column_stack([kw_quantile(u, a, b) for u in probs])

    def posterior(self, th=None, probs=(0.025, 0.975)):
        """Posterior mean and quantiles of each latent P_i given Y_i."""
        th = self.theta if th is None else th
        _, w, _, _, _ = self._post(th)
        mean = (w * P_GRID).sum(1)
        cw = np.cumsum(w, axis=1)
        qs = [P_GRID[np.argmax(cw >= u, axis=1)] for u in probs]
        return mean, np.column_stack(qs)

    def cdf(self, yy, th=None):
        """Marginal P(Y_i <= yy_i)."""
        th = self.theta if th is None else th
        _, _, mu, a, b = self._unpack(th)
        lp = kw_logpdf_t(a[:, None], b[:, None]) + LOGW
        F = stats.binom.cdf(np.asarray(yy)[:, None], self.m[:, None], P_GRID[None, :])
        return (np.exp(lp) * F).sum(1)

    def quantile_residuals(self, seed=0):
        """Randomised quantile residuals (Dunn and Smyth, 1996)."""
        rng = np.random.default_rng(seed)
        hi = np.clip(self.cdf(self.y), 1e-12, 1 - 1e-12)
        lo = np.where(self.y > 0, self.cdf(self.y - 1), 0.0)
        u = lo + rng.uniform(size=len(self.y)) * (hi - lo)
        return stats.norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))

    def simulate(self, rng, th=None):
        th = self.theta if th is None else th
        _, _, mu, a, b = self._unpack(th)
        P = kw_quantile(rng.uniform(size=len(mu)), a, b)
        return rng.binomial(self.m.astype(int), P), P


# ------------------------------------------------------------------ competitors
class KwQR:
    """Kumaraswamy quantile regression fitted to the observed proportion
    (Mitnik and Baek, 2013), after the Smithson-Verkuilen squeeze for 0 and 1."""

    def __init__(self, p, X, tau=0.5, cluster=None):
        n = len(p)
        self.p = (np.asarray(p, float) * (n - 1) + 0.5) / n
        self.X, self.tau, self.cluster = np.asarray(X, float), tau, cluster
        self.k = self.X.shape[1]

    def _ll_i(self, th):
        mu = special.expit(self.X @ th[:self.k])
        a = np.exp(th[self.k])
        b = kw_b(mu, a, self.tau)
        return (np.log(a) + np.log(b) + (a - 1) * np.log(self.p)
                + (b - 1) * np.log1p(-self.p ** a))

    def fit(self):
        th0 = np.r_[np.linalg.lstsq(self.X, special.logit(self.p), rcond=None)[0], np.log(2.0)]
        f = lambda th: -self._ll_i(th).sum()
        r = optimize.minimize(f, th0, method="BFGS", options={"gtol": 1e-8, "maxiter": 2000})
        self.theta, self.loglik = r.x, -r.fun
        self.cov, self.cov_robust = _sandwich(self._ll_i, r.x, self.cluster)
        self.se, self.se_robust = np.sqrt(np.diag(self.cov)), np.sqrt(np.diag(self.cov_robust))
        return self


class BinomialGLM:
    """Logistic regression on the effective counts (no overdispersion)."""

    def __init__(self, y, m, X, cluster=None):
        self.y, self.m, self.X, self.cluster = (np.asarray(y, float), np.asarray(m, float),
                                                np.asarray(X, float), cluster)

    def _ll_i(self, th):
        eta = self.X @ th
        return self.y * eta - self.m * np.logaddexp(0, eta)

    def fit(self):
        th0 = np.linalg.lstsq(self.X, special.logit(np.clip((self.y + .5) / (self.m + 1), 1e-4, 1 - 1e-4)), rcond=None)[0]
        f = lambda th: -self._ll_i(th).sum()
        g = lambda th: -self.X.T @ (self.y - self.m * special.expit(self.X @ th))
        r = optimize.minimize(f, th0, jac=g, method="BFGS", options={"gtol": 1e-9})
        self.theta, self.loglik = r.x, -r.fun
        self.cov, self.cov_robust = _sandwich(self._ll_i, r.x, self.cluster)
        self.se, self.se_robust = np.sqrt(np.diag(self.cov)), np.sqrt(np.diag(self.cov_robust))
        self.aic = -2 * self.loglik + 2 * len(r.x)
        return self


class BetaBinomialReg:
    """Beta-binomial regression for the mean of P_i (logit link), precision phi."""

    def __init__(self, y, m, X, cluster=None):
        self.y, self.m, self.X, self.cluster = (np.asarray(y, float), np.asarray(m, float),
                                                np.asarray(X, float), cluster)
        self.k = self.X.shape[1]
        self.logC = (special.gammaln(self.m + 1) - special.gammaln(self.y + 1)
                     - special.gammaln(self.m - self.y + 1))

    def _ll_i(self, th):
        mu = special.expit(self.X @ th[:self.k])
        phi = np.exp(th[self.k])
        al, be = mu * phi, (1 - mu) * phi
        return self.logC + special.betaln(self.y + al, self.m - self.y + be) - special.betaln(al, be)

    def fit(self):
        th0 = np.r_[np.linalg.lstsq(self.X, special.logit(np.clip((self.y + .5) / (self.m + 1), 1e-4, 1 - 1e-4)), rcond=None)[0], np.log(5.0)]
        f = lambda th: -self._ll_i(th).sum()
        r = optimize.minimize(f, th0, method="BFGS", options={"gtol": 1e-8, "maxiter": 2000})
        self.theta, self.loglik = r.x, -r.fun
        self.cov, self.cov_robust = _sandwich(self._ll_i, r.x, self.cluster)
        self.se, self.se_robust = np.sqrt(np.diag(self.cov)), np.sqrt(np.diag(self.cov_robust))
        self.aic = -2 * self.loglik + 2 * len(r.x)
        return self

    def posterior_mean(self):
        mu = special.expit(self.X @ self.theta[:self.k])
        phi = np.exp(self.theta[self.k])
        return (self.y + mu * phi) / (self.m + phi)


def _sandwich(ll_i, th, cluster, eps=1e-5):
    """Model-based and cluster-robust covariance from numerical derivatives."""
    p = len(th)
    S = np.zeros((len(ll_i(th)), p))
    for j in range(p):
        e = np.zeros(p); e[j] = eps
        S[:, j] = (ll_i(th + e) - ll_i(th - e)) / (2 * eps)
    Hm = np.zeros((p, p))
    for j in range(p):
        e = np.zeros(p); e[j] = eps
        gp = np.array([(ll_i(th + e + d) - ll_i(th + e - d)).sum() / (2 * eps) for d in np.eye(p) * eps])
        gm = np.array([(ll_i(th - e + d) - ll_i(th - e - d)).sum() / (2 * eps) for d in np.eye(p) * eps])
        Hm[:, j] = -(gp - gm) / (2 * eps)
    Hm = 0.5 * (Hm + Hm.T)
    cov = np.linalg.inv(Hm)
    if cluster is not None:
        g = np.asarray(cluster)
        Sc = np.vstack([S[g == c].sum(0) for c in np.unique(g)])
        G = len(np.unique(g)); adj = G / (G - 1.0)
    else:
        Sc, adj = S, len(S) / (len(S) - 1.0)
    return cov, cov @ (adj * Sc.T @ Sc) @ cov
