"""Write LaTeX tables and number macros from the saved results (no hand-typed numbers).
Outputs manuscript/numbers.tex and manuscript/tab_*.tex
"""
import os, json, re
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT, MS = os.path.join(ROOT, "output"), os.path.join(ROOT, "manuscript")
mac = []


def signfix(t):
    return re.sub(r"(?<![\w$\-])([+-])(?=\d)", lambda m: "\\ensuremath{-}" if m.group(1) == "-" else "\\ensuremath{+}", t)


def nm(k, v, fmt="{:.2f}"):
    val = v if isinstance(v, str) else fmt.format(v)
    mac.append(f"\\newcommand{{\\{k}}}{{{signfix(val)}}}")


def f(v, d=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    t = f"{v:.{d}f}"
    if float(t) == 0:
        t = t.lstrip("-")              # no "-0.0"
    return signfix(t)


R = json.load(open(os.path.join(OUT, "app_results.json")))
C = json.load(open(os.path.join(OUT, "checks.json")))
main = pd.read_csv(os.path.join(OUT, "app_main.csv"))
comp = pd.read_csv(os.path.join(OUT, "app_compare.csv"))
tau = pd.read_csv(os.path.join(OUT, "app_tau.csv"))
deff = pd.read_csv(os.path.join(OUT, "app_deff.csv"))
est = pd.read_csv(os.path.join(OUT, "app_estimates.csv"))
d = pd.read_csv(os.path.join(ROOT, "data", "analysis.csv"))

# ------------------------------------------------------------ data and checks
nm("Nobs", R["N"], "{:d}"); nm("nmin", R["n_range"][0], "{:d}"); nm("nmax", R["n_range"][1], "{:d}")
nm("mmin", R["m_range"][0], "{:d}"); nm("mmax", R["m_range"][1], "{:d}")
nm("pzdmin", 100 * R["p_range"][0], "{:.1f}"); nm("pzdmax", 100 * R["p_range"][1], "{:.1f}")
def sci(x, d=1):
    m, e = f"{x:.{d}e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


nm("pmferr", sci(C["pmf_max_abs_err"]), "{}")
nm("scoreerr", sci(C["score_max_abs_diff"], 0), "{}")
nm("jacpoints", f"{list(C['jacobian_det_negative'].values())[0][1]:,}".replace(",", "{,}"), "{}")
from importlib import util
spec = util.spec_from_file_location("kbqr", os.path.join(HERE, "kbqr.py")); kb = util.module_from_spec(spec); spec.loader.exec_module(kb)
nm("gridnodes", f"{len(kb.TGRID):,}".replace(",", "{,}"), "{}")

# ------------------------------------------------------------ application macros
mrow = main.set_index("param")
for key, nmn in [("edu", "Education (10 pp)"), ("fac", "Facility delivery (10 pp)"), ("yB", "Round 2018"), ("yC", "Round 2023-24")]:
    r = mrow.loc[nmn]
    nm(f"b{key}", r.est, "{:.3f}"); nm(f"rse{key}", r.se_robust, "{:.3f}"); nm(f"se{key}", r.se, "{:.3f}")
    nm(f"OR{key}", r["or"], "{:.2f}"); nm(f"ORlo{key}", r.or_lo, "{:.2f}"); nm(f"ORhi{key}", r.or_hi, "{:.2f}")
    nm(f"p{key}", r.p_robust, "{:.2f}" if r.p_robust >= 0.01 else ("{:.3f}" if r.p_robust >= 0.001 else "{:.0e}"))
    nm(f"pct{key}", 100 * (1 - r["or"]), "{:.0f}")
a = R["main"]["a"]; la_se = mrow.loc["log a"].se_robust
nm("ahat", a, "{:.2f}"); nm("ahatlo", a * np.exp(-1.96 * la_se), "{:.2f}"); nm("ahathi", a * np.exp(1.96 * la_se), "{:.2f}")
nm("aicKB", R["aic"]["kbqr"], "{:.1f}"); nm("aicBB", R["aic"]["bb"], "{:.1f}"); nm("aicGL", R["aic"]["glm"], "{:.0f}")
nm("dAICbb", R["aic"]["bb"] - R["aic"]["kbqr"], "{:.1f}")
nm("kwa", R["kwqr_a"], "{:.2f}")
for lab in ("round", "north"):
    s = R[f"shape_{lab}"]
    nm(f"LRshape{lab}", s["lr"], "{:.2f}"); nm(f"pshape{lab}", s["p"], "{:.2f}"); nm(f"dfshape{lab}", s["df"], "{:d}")
nm("swp", R["rqr_shapiro_p_median"], "{:.2f}"); nm("swshare", 100 * R["rqr_shapiro_p_share_lt05"], "{:.0f}")
nm("hnout", R["halfnormal_outside"], "{:d}")
nm("pearson", R["pearson"], "{:.1f}"); nm("pearsonp", R["pearson_boot_p"], "{:.2f}")
for yr, L in (("2013", "A"), ("2018", "B"), ("2024", "C")):
    nm(f"moran{L}", R["moran"][yr][0], "{:.2f}"); nm(f"moranp{L}", R["moran"][yr][1], "{:.2f}")
nm("nedges", R["n_adjacent_pairs"], "{:d}")
for c, L in (("edu", "edu"), ("fac", "fac"), ("y24", "yC")):
    lo, hi, slo, shi = R["loo_range"][c]
    nm(f"loo{L}min", lo, "{:.3f}"); nm(f"loo{L}max", hi, "{:.3f}")
nm("widthratio", R["width_ratio_median_2024"], "{:.2f}")
nm("maxshift", R["max_shift_2024"], "{:.1f}"); nm("maxshiftstate", R["max_shift_state_2024"].replace("FCT Abuja", "the FCT"), "{}")
ek = R["ekiti2013"]
nm("ekitipost", ek["post_mean"], "{:.1f}"); nm("ekitilo", ek["post_lo"], "{:.1f}"); nm("ekitihi", ek["post_hi"], "{:.1f}")
for yr, L in ((2013, "A"), (2018, "B"), (2024, "C")):
    nm(f"medfit{L}", est[est.year == yr].fit_median.median(), "{:.1f}")
    nm(f"meddir{L}", est[est.year == yr].direct.median(), "{:.1f}")
tr = tau.set_index("tau")
nm("aictauA", tr.loc[0.25, "aic"], "{:.1f}"); nm("aictauB", tr.loc[0.5, "aic"], "{:.1f}"); nm("aictauC", tr.loc[0.75, "aic"], "{:.1f}")
nm("deffedumin", deff.edu.min(), "{:.3f}"); nm("deffedumax", deff.edu.max(), "{:.3f}")
nm("defffacmin", deff.fac.min(), "{:.3f}"); nm("defffacmax", deff.fac.max(), "{:.3f}")
nm("deffamin", deff.a.min(), "{:.2f}"); nm("deffamax", deff.a.max(), "{:.2f}")
e24 = est[est.year == 2024].sort_values("post_mean", ascending=False)
nm("topstate", e24.state.iloc[0], "{}"); nm("toppost", e24.post_mean.iloc[0], "{:.1f}")
nm("toplo", e24.post_lo.iloc[0], "{:.1f}"); nm("tophi", e24.post_hi.iloc[0], "{:.1f}")
nm("ngtfifty", int((e24.post_lo > 50).sum()), "{:d}")
nm("ngtthirty", int((e24.post_mean > 30).sum()), "{:d}")
rho_cols = []

# ------------------------------------------------------------ table: application comparison
rows = []
names = ["Intercept", "Education (10 pp)", "Facility delivery (10 pp)", "Round 2018", "Round 2023-24"]
lab = {"Intercept": "Intercept", "Education (10 pp)": "Education (per 10 pp)", "Facility delivery (10 pp)": "Facility delivery (per 10 pp)",
       "Round 2018": "Round 2018", "Round 2023-24": "Round 2023--24"}
cr = comp.set_index("param")
for p in names:
    r = cr.loc[p]
    rows.append(f"{lab[p]} & {f(r.kbqr)} ({f(r.kbqr_rse)}) & {f(r.kwqr)} ({f(r.kwqr_rse)}) & {f(r.bb)} ({f(r.bb_rse)}) & {f(r.glm)} ({f(r.glm_rse)}) \\\\")
kb_la = mrow.loc["log a"]
rows.append("\\midrule")
rows.append(f"Shape or precision & $a={a:.2f}$ & $a={R['kwqr_a']:.2f}$ & $\\phi={R['bb_phi']:.1f}$ & -- \\\\")
rows.append(f"Log-likelihood & {f(R['loglik']['kbqr'], 1)} & -- & {f(R['loglik']['bb'], 1)} & {f(R['loglik']['glm'], 1)} \\\\")
rows.append(f"AIC & {R['aic']['kbqr']:.1f} & -- & {R['aic']['bb']:.1f} & {R['aic']['glm']:.0f} \\\\")
open(os.path.join(MS, "tab_app.tex"), "w").write("\n".join(rows) + "\n")

# screening and the GLM's two standard errors
scr = pd.read_csv(os.path.join(OUT, "app_screening.csv"))
nm("nscreen", len(scr), "{:d}")
main_row = scr[scr.covariates == "edu + fac"].iloc[0]
nm("aicgapmain", main_row.AIC - scr.AIC.min(), "{:.1f}"); nm("bicgapmain", main_row.BIC - scr.BIC.min(), "{:.2f}")
nm("aicbestmodel", scr.sort_values("AIC").covariates.iloc[0].replace("edu", "education").replace("fac", "facility delivery").replace("north", "the northern indicator").replace(" + ", ", ", 1).replace(" + ", " and "), "{}")
nm("bicbestmodel", scr.sort_values("BIC").covariates.iloc[0].replace("edu", "education").replace("anc", "four or more antenatal visits").replace("fac", "facility delivery").replace(" + ", " and "), "{}")
nm("aicthird", np.sort(scr.AIC.values)[2] - scr.AIC.min(), "{:.1f}")
cc = d[["edu", "fac", "anc", "pool", "nomedia", "north"]].corr().abs().values[np.triu_indices(6, 1)]
nm("corrmin", cc.min(), "{:.2f}"); nm("corrmax", cc.max(), "{:.2f}")
nm("glmseedu", cr.loc["Education (10 pp)"].glm_se, "{:.3f}"); nm("glmrseedu", cr.loc["Education (10 pp)"].glm_rse, "{:.3f}")
nm("kwbedu", cr.loc["Education (10 pp)"].kwqr, "{:.3f}"); nm("bbbedu", cr.loc["Education (10 pp)"].bb, "{:.3f}")
nm("glbedu", cr.loc["Education (10 pp)"].glm, "{:.3f}")
nm("meangap", 100 * (1 - cr.loc["Education (10 pp)"].bb / cr.loc["Education (10 pp)"].kbqr), "{:.0f}")
nm("bbphi", R["bb_phi"], "{:.1f}")
nm("nzeros", R["zeros"], "{:d}")
# spatial check (06_spatial_check.py): Moran's I medians over 200 residual randomisations
SP = json.load(open(os.path.join(OUT, "app_spatial.json")))
for yr, L in (("2013", "A"), ("2018", "B"), ("2024", "C")):
    nm(f"moranmed{L}", SP["main"]["moran"][yr]["I_median"], "{:.2f}"); nm(f"moranpmed{L}", SP["main"]["moran"][yr]["p_median"], "{:.2f}")
nm("moranshareC", 100 * SP["main"]["moran"]["2024"]["share_p_lt05"], "{:.0f}")
nm("northmoranC", SP["north"]["moran"]["2024"]["I_median"], "{:.2f}"); nm("northmoranpC", SP["north"]["moran"]["2024"]["p_median"], "{:.2f}")
nt, ns = SP["north"]["theta"], SP["north"]["se_robust"]
nm("northbedu", nt[1], "{:.3f}"); nm("northrseedu", ns[1], "{:.3f}"); nm("northbfac", nt[2], "{:.3f}"); nm("northrsefac", ns[2], "{:.3f}")
nm("northbnorth", nt[3], "{:.2f}"); nm("northrsenorth", ns[3], "{:.2f}")

nm("aictaurange", tau.aic.max() - tau.aic.min(), "{:.1f}")
_ord = scr.sort_values("AIC").covariates.tolist()
nm("ntopedu", next((i for i, c in enumerate(_ord) if "edu" not in c), len(_ord)), "{:d}")

for yr, L in ((2013, "A"), (2018, "B"), (2024, "C")):
    nm(f"nzero{L}", int(((d.year == yr) & (d.y == 0)).sum()), "{:d}")

# ------------------------------------------------------------ table: tau and design effect
rows = []
for t_ in (0.25, 0.5, 0.75):
    r = tr.loc[t_]
    rows.append(f"$\\tau={t_:g}$ & {f(r.b1)} ({f(r.rse1)}) & {f(r.b2)} ({f(r.rse2)}) & {f(r.b4)} ({f(r.rse4)}) & {np.exp(r.b5):.2f} & {r.aic:.1f} \\\\")
rows.append("\\midrule")
for _, r in deff.iterrows():
    rows.append(f"$\\delta={r.deff:g}$ & {f(r.edu)} ({f(r.edu_rse)}) & {f(r.fac)} ({f(r.fac_rse)}) & {f(r.y24)} & {r.a:.2f} & -- \\\\")
open(os.path.join(MS, "tab_sens.tex"), "w").write("\n".join(rows) + "\n")

# ------------------------------------------------------------ simulation
if os.path.exists(os.path.join(OUT, "sim_raw.json")):
    S = json.load(open(os.path.join(OUT, "sim_raw.json")))
    T = S["truth"]; truth = np.r_[T["beta"], T["log_a"]]
    reps = pd.DataFrame(S["reps"])
    summ = []
    truth_E = np.r_[S["truth_E"], T["log_a"]]
    for sc in "ABCDE":
        g = reps[reps.scen == sc]
        tr_s = truth if sc != "E" else truth_E
        for meth in ("kb", "kw", "gl"):
            ok = g[f"{meth}_est"].notna() if f"{meth}_est" in g else []
            E = np.array(g.loc[ok, f"{meth}_est"].tolist()); SE = np.array(g.loc[ok, f"{meth}_se"].tolist())
            RSE = np.array(g.loc[ok, f"{meth}_rse"].tolist())
            good = np.all(np.isfinite(SE), axis=1) & np.all(SE > 0, axis=1)
            E, SE, RSE = E[good], SE[good], RSE[good]
            row = dict(scen=sc, meth=meth, R=len(E), fails=int(len(g) - len(E)))
            for j, pname in ((1, "edu"), (2, "fac"), (4, "y24")):
                if sc == "E" and pname == "y24":
                    continue
                err = E[:, j] - tr_s[j]
                row[f"{pname}_bias"] = err.mean(); row[f"{pname}_rmse"] = np.sqrt((err ** 2).mean())
                row[f"{pname}_cp"] = 100 * np.mean(np.abs(err) <= 1.959964 * SE[:, j])
                row[f"{pname}_cpr"] = 100 * np.mean(np.abs(err) <= 1.959964 * RSE[:, j])
                row[f"{pname}_sdratio"] = np.mean(SE[:, j]) / np.std(E[:, j], ddof=1)
            if meth in ("kb", "kw"):
                row["a_med"] = float(np.median(np.exp(E[:, -1]))); row["loga_bias"] = float(np.mean(E[:, -1] - tr_s[-1]))
            summ.append(row)
        pr = dict(scen=sc, meth="pred", kb=g.kb_pred_rmse.mean(), bb=g.bb_pred_rmse.mean(), dir=g.dir_pred_rmse.mean())
        summ.append(pr)
    sm = pd.DataFrame(summ); sm.to_csv(os.path.join(OUT, "sim_summary.csv"), index=False)
    ML = {"kb": "KBQR", "kw": "KwQR", "gl": "Binomial GLM"}
    SL = {"A": "A: as observed", "B": "B: $m_i$ halved", "C": "C: $m_i$ four times", "D": "D: logit-normal", "E": "E: one round"}
    rows = []
    for sc in "ABCDE":
        for k, meth in enumerate(("kb", "kw", "gl")):
            r = sm[(sm.scen == sc) & (sm.meth == meth)].iloc[0]
            first = f"\\multirow{{3}}{{*}}{{{SL[sc]}}}" if k == 0 else ""
            rows.append(f"{first} & {ML[meth]} & {f(100 * r.edu_bias, 1)} & {f(100 * r.edu_rmse, 1)} & {r.edu_cp:.1f} & "
                        f"{f(100 * r.fac_bias, 1)} & {f(100 * r.fac_rmse, 1)} & {r.fac_cp:.1f} \\\\")
        if sc != "E":
            rows.append("\\addlinespace[2pt]")
    open(os.path.join(MS, "tab_sim.tex"), "w").write("\n".join(rows) + "\n")
    rows = []
    for sc in "ABCDE":
        r = sm[(sm.scen == sc) & (sm.meth == "pred")].iloc[0]
        kbr = sm[(sm.scen == sc) & (sm.meth == "kb")].iloc[0]; kwr = sm[(sm.scen == sc) & (sm.meth == "kw")].iloc[0]
        rows.append(f"{SL[sc]} & {100 * r.dir:.2f} & {100 * r.bb:.2f} & {100 * r.kb:.2f} & {kbr.a_med:.2f} & {kwr.a_med:.2f} \\\\")
    open(os.path.join(MS, "tab_simpred.tex"), "w").write("\n".join(rows) + "\n")
    g = lambda sc, meth, col: sm[(sm.scen == sc) & (sm.meth == meth)].iloc[0][col]
    nm("simR", S["R"], "{:d}"); nm("atrue", np.exp(truth[5]), "{:.2f}")
    nm("btrueedu", truth[1], "{:.3f}"); nm("btruefac", truth[2], "{:.3f}")
    nm("sdln", S["sd_logitnormal"], "{:.2f}")
    SL2 = ("edu", "fac")
    rng = lambda meth, col, scs: [g(sc, meth, f"{p_}_{col}") for sc in scs for p_ in SL2]
    nm("kbcpmin", min(rng("kb", "cp", "ABC")), "{:.1f}"); nm("kbcpmax", max(rng("kb", "cp", "ABC")), "{:.1f}")
    nm("kbcprmin", min(rng("kb", "cpr", "ABC")), "{:.1f}"); nm("kbcprmax", max(rng("kb", "cpr", "ABC")), "{:.1f}")
    pgb = [100 * (1 - sm[(sm.scen == sc) & (sm.meth == "pred")].iloc[0].kb / sm[(sm.scen == sc) & (sm.meth == "pred")].iloc[0].bb) for sc in "ABCE"]
    nm("predgainbbmin", min(pgb), "{:.0f}"); nm("predgainbbmax", max(pgb), "{:.0f}")
    kam = [g(sc, "kb", "a_med") for sc in "ABCDE"]
    nm("kbamedmin", min(kam), "{:.2f}"); nm("kbamedmax", max(kam), "{:.2f}")
    nm("kbbiasmax", max(abs(100 * v) for v in rng("kb", "bias", "ABC")), "{:.1f}")
    nm("kbsdrmin", min(rng("kb", "sdratio", "ABC")), "{:.2f}"); nm("kbsdrmax", max(rng("kb", "sdratio", "ABC")), "{:.2f}")
    nm("glcpmin", min(rng("gl", "cp", "ABCD")), "{:.0f}"); nm("glcpmax", max(rng("gl", "cp", "ABCD")), "{:.0f}")
    nm("glcprmin", min(rng("gl", "cpr", "ABCD")), "{:.1f}"); nm("glcprmax", max(rng("gl", "cpr", "ABCD")), "{:.1f}")
    nm("glsdrmin", min(rng("gl", "sdratio", "ABCD")), "{:.2f}"); nm("glsdrmax", max(rng("gl", "sdratio", "ABCD")), "{:.2f}")
    nm("glbiasmax", max(abs(100 * v) for v in rng("gl", "bias", "ABC")), "{:.1f}")
    nm("kwcpmin", min(rng("kw", "cp", "ABC")), "{:.1f}"); nm("kwcpmax", max(rng("kw", "cp", "ABC")), "{:.1f}")
    nm("kwbiasmax", max(abs(100 * v) for v in rng("kw", "bias", "ABC")), "{:.1f}")
    nm("kbbiaseduDrel", 100 * abs(g("D", "kb", "edu_bias") / truth[1]), "{:.0f}")
    nm("kwbiaseduDrel", 100 * abs(g("D", "kw", "edu_bias") / truth[1]), "{:.0f}")
    nm("kbcpeduD", g("D", "kb", "edu_cp"), "{:.1f}"); nm("kbcpfacD", g("D", "kb", "fac_cp"), "{:.1f}")
    nm("kbcpeduE", g("E", "kb", "edu_cp"), "{:.1f}"); nm("kbcpfacE", g("E", "kb", "fac_cp"), "{:.1f}")
    nm("failsKB", int(sum(g(sc, "kb", "fails") for sc in "ABCDE")), "{:d}")
    for sc in "ABCDE":
        pr = sm[(sm.scen == sc) & (sm.meth == "pred")].iloc[0]
        nm(f"predgain{sc}", 100 * (1 - pr.kb / pr.dir), "{:.0f}")
        nm(f"predgainbb{sc}", 100 * (1 - pr.kb / pr.bb), "{:.1f}")
        nm(f"kwamed{sc}", g(sc, "kw", "a_med"), "{:.2f}"); nm(f"kbamed{sc}", g(sc, "kb", "a_med"), "{:.2f}")
        nm(f"kwbiasedu{sc}", 100 * g(sc, "kw", "edu_bias"), "{:.1f}"); nm(f"glbiasedu{sc}", 100 * g(sc, "gl", "edu_bias"), "{:.1f}")
        nm(f"kbbiasedu{sc}", 100 * g(sc, "kb", "edu_bias"), "{:.1f}")
        nm(f"kbsdratioedu{sc}", g(sc, "kb", "edu_sdratio"), "{:.2f}")
open(os.path.join(MS, "numbers.tex"), "w").write("\n".join(mac) + "\n")
print(len(mac), "macros")
