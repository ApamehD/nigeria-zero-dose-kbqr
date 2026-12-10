"""Figures for the paper (PNG, 400 dpi, 5.2 in = JSMTA text width).
fig1_kb_law.png    latent Kumaraswamy laws and induced count distributions
fig2_fit.png       zero-dose vs maternal education with fitted latent quantiles, by round
fig3_maps.png      2023-24: direct estimate vs KBQR posterior mean
fig4_diag.png      randomised quantile residuals: normal QQ and half-normal envelope
"""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize
from scipy import special, stats
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from kbqr import KBQR, kw_b, kw_quantile

FIG = os.path.join(ROOT, "figures"); OUT = os.path.join(ROOT, "output")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "axes.titlelocation": "left", "legend.frameon": False})
ROUND_COL = {2013: "#9ecae1", 2018: "#4292c6", 2024: "#08306b"}
ROUND_LAB = {2013: "2013", 2018: "2018", 2024: "2023-24"}


def letter(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def fig1():
    mu0, m0, shapes = 0.2, 40, [0.7, 1.5, 3.0, 6.0]
    cols = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]
    p = np.linspace(1e-4, 0.9999, 4000)
    fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.0), gridspec_kw={"wspace": 0.42})
    ymax = 0
    for a, c in zip(shapes, cols):
        b = kw_b(mu0, a, 0.5)
        f = a * b * p ** (a - 1) * (1 - p ** a) ** (b - 1)
        ymax = max(ymax, f[p > 0.02].max())
        axs[0].plot(p, f, color=c, lw=1.4, label=f"a = {a:g}")
        mod = KBQR(np.arange(m0 + 1), np.full(m0 + 1, m0), np.ones((m0 + 1, 1)))
        pmf = np.exp(mod.loglik_i(np.r_[special.logit(mu0), np.log(a)]))
        axs[1].plot(np.arange(m0 + 1), pmf, color=c, lw=1.2, marker="o", ms=2.2)
    axs[0].axvline(mu0, color="0.55", lw=0.8, ls=(0, (3, 2)), zorder=0, label="median")
    axs[0].set_xlim(0, 1); axs[0].set_ylim(0, 1.06 * ymax)
    axs[0].set_xlabel("Latent proportion $p$"); axs[0].set_ylabel("Density")
    axs[0].set_title("Shape $a$ sets the spread", fontsize=9)
    axs[0].legend(loc="upper right", handlelength=1.4, borderaxespad=0.1)
    axs[1].set_xlim(-1, m0 + 1); axs[1].set_ylim(0, None)
    axs[1].set_xlabel(f"Count $y$ out of $m$ = {m0}"); axs[1].set_ylabel("Probability")
    axs[1].set_title("and the overdispersion of counts", fontsize=9)
    letter(axs[0], "a"); letter(axs[1], "b")
    return fig


def fig2():
    d = pd.read_csv(os.path.join(ROOT, "data", "analysis.csv"))
    T = json.load(open(os.path.join(OUT, "app_truth.json")))
    beta, a = np.array(T["beta"]), np.exp(T["log_a"])
    fig, axs = plt.subplots(1, 3, figsize=(5.2, 2.0), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, yr in zip(axs, (2013, 2018, 2024)):
        s = d[d.year == yr]
        # facility delivery follows education within the round (least squares), so the curve
        # describes a typical state rather than an unrealistic profile
        c1, c0 = np.polyfit(s.edu, s.fac, 1)
        e = np.linspace(s.edu.min(), s.edu.max(), 200)
        X = np.column_stack([np.ones_like(e), e, c0 + c1 * e, np.full_like(e, yr == 2018), np.full_like(e, yr == 2024)])
        mu = special.expit(X @ beta); b = kw_b(mu, a, 0.5)
        q10, q50, q90 = (100 * kw_quantile(u, a, b) for u in (0.1, 0.5, 0.9))
        ax.fill_between(10 * e, q10, q90, color=ROUND_COL[yr], alpha=0.22, lw=0)
        ax.plot(10 * e, q50, color=ROUND_COL[yr] if yr != 2013 else "#6baed6", lw=1.6)
        ax.scatter(10 * s.edu, 100 * s.p_zd, s=4 + s.m / 6, color="0.25", alpha=0.75, lw=0, zorder=3)
        ax.set_title(ROUND_LAB[yr], fontsize=9)
        ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75]); ax.margins(y=0.04)
    fig.supxlabel("Mothers with secondary education (%)", fontsize=9, y=-0.06)
    axs[0].set_ylabel("Zero-dose children (%)")
    axs[0].set_ylim(-2, 90)
    return fig


def fig3():
    est = pd.read_csv(os.path.join(OUT, "app_estimates.csv"))
    e = est[est.year == 2024].copy()
    e["key"] = e.state.replace({"FCT Abuja": "Federal Capital Territory"})
    geo = {}
    for line in open(os.path.join(ROOT, "data", "raw", "nga_adm1_simplified.txt")):
        name, lon, lat, parts = line.rstrip("\n").split(";")
        geo[name] = [np.array([[float(v) for v in pt.split()] for pt in part.split(",")]) for part in parts.split("|")]
    norm = Normalize(0, 85)
    cmap = plt.get_cmap("magma_r")
    fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.35), gridspec_kw={"wspace": 0.02})
    for ax, col, ttl in zip(axs, ["direct", "post_mean"], ["Direct estimate", "KBQR posterior mean"]):
        patches, vals = [], []
        for _, r in e.iterrows():
            for ring in geo[r.key]:
                patches.append(Polygon(ring, closed=True)); vals.append(r[col])
        pc = PatchCollection(patches, cmap=cmap, norm=norm, edgecolor="white", linewidth=0.4)
        pc.set_array(np.array(vals)); ax.add_collection(pc)
        ax.set_xlim(2.5, 14.8); ax.set_ylim(4.1, 14.0); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(ttl, fontsize=9)
    cb = fig.colorbar(pc, ax=axs, fraction=0.03, pad=0.02)
    cb.set_label("Zero-dose children, 2023-24 (%)", fontsize=8); cb.ax.tick_params(labelsize=7)
    cb.outline.set_linewidth(0.4)
    letter(axs[0], "a"); letter(axs[1], "b")
    return fig


def fig4():
    r = pd.read_csv(os.path.join(OUT, "app_resid.csv")).rqr.values
    hn = pd.read_csv(os.path.join(OUT, "app_halfnormal.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(5.2, 1.9), gridspec_kw={"wspace": 0.38})
    (osm, osr), (sl, ic, _) = stats.probplot(r, dist="norm")
    axs[0].plot(osm, osm, color="0.6", lw=0.8)
    axs[0].scatter(osm, osr, s=9, color="#2171b5", lw=0)
    axs[0].set_xlabel("Normal quantiles"); axs[0].set_ylabel("Quantile residuals")
    axs[0].set_title("Residuals follow the normal line", fontsize=9)
    axs[1].fill_between(hn.theor, hn.lo, hn.hi, color="0.85", lw=0)
    axs[1].plot(hn.theor, hn.med, color="0.55", lw=0.8)
    axs[1].scatter(hn.theor, hn.obs, s=9, color="#2171b5", lw=0, zorder=3)
    axs[1].set_xlabel("Half-normal quantiles"); axs[1].set_ylabel("|Quantile residual|")
    axs[1].set_title("and stay inside the envelope", fontsize=9)
    for ax in axs:
        ax.margins(0.04)
    letter(axs[0], "a"); letter(axs[1], "b")
    return fig


if __name__ == "__main__":
    names = {"1": (fig1, "fig1_kb_law.png"), "2": (fig2, "fig2_fit.png"),
             "3": (fig3, "fig3_maps.png"), "4": (fig4, "fig4_diag.png")}
    for w in sys.argv[1:] or ["1", "2", "3", "4"]:
        fn, name = names[w]
        fig = fn(); fig.savefig(os.path.join(FIG, name)); plt.close(fig)
    print("ok")
