"""Figures 5 (shift), 6 (failure modes), 8 (robustness / gate), 9 (physics variants)."""
import pickle, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figs_main import C, lab, save, MM
from report_fail import classes

def fig_shift():
    S = pickle.load(open("shift_results.pkl", "rb")); S2 = pickle.load(open("shift2_results.pkl", "rb"))
    fams = ["dispatch", "topology", "weak", "sevtau", "ops"]; names = ["Re-dispatch", "N-1 topology", "Reduced\nseverity", "Increased\nseverity", "Operations-\nlike"]
    strat = [("Base-calibrated", lambda f: S[(f, "none")], C["black"]), ("+100 shifted\ncases", lambda f: S[(f, "recal100")], C["sky"]),
             ("Mixture-trained\n& calibrated", lambda f: S2[(f, "crc")], C["green"]), ("Calibrated on\nshifted data only", lambda f: S[(f, "shift_only")], C["verm"])]
    fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 62 * MM)); w = 0.2
    for a, (fld, yl) in zip(axs, (("fdr", "Mean test false-dismissal rate / %"), ("far", "Mean test false-alarm rate / %"))):
        for j, (lb, g, col) in enumerate(strat):
            v = [100 * np.mean(g(f)[fld]) for f in fams]
            a.bar(np.arange(len(fams)) + (j - 1.5) * w, v, w * 0.92, color=col, label=lb if fld == "fdr" else None)
        a.set_xticks(range(len(fams))); a.set_xticklabels(names, fontsize=6.2); a.set_ylabel(yl)
    b = 100 * np.mean(S[("base", "none")]["fdr"]); axs[0].axhline(5, color="black", ls="--", lw=0.8); axs[0].text(4.55, 5.8, r"$\alpha$", fontsize=8)
    axs[0].legend(fontsize=6, loc="upper left", ncol=1); lab(axs[0], "a"); lab(axs[1], "b"); fig.tight_layout(w_pad=1.5); save(fig, "Fig5")

def fig_fail():
    F = pickle.load(open("fail_results.pkl", "rb")); cl = classes(F, "crc")
    keep = [("Time to loss of synchronism", "Time to loss of synchronism"), ("Critical group (G = generator number)", "Separating machines"), ("Fault clearing time", "Clearing time"), ("Loading", "Loading")]
    rows = []
    for g, ttl in keep:
        rows.append(("H", ttl))
        for lb, n, p, ci, t in cl[g]: rows.append((ttl, lb, n, p, ci))
    fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 88 * MM), gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axs[0]; y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        if r[0] == "H": ax.text(-1.0, yi, r[1], ha="right", va="center", fontsize=6.6, weight="bold"); continue
        ttl, lb, n, p, ci = r; col = C["verm"] if p > 0.1 else C["blue"]
        ax.errorbar(100 * p, yi, xerr=[[100 * (p - ci[0])], [100 * (ci[1] - p)]], fmt="o", color=col, ms=3.5, capsize=2, lw=0.9)
        ax.text(-1.0, yi, f"{lb}  (n={n})", ha="right", va="center", fontsize=6.2)
    ax.axvline(5, color="black", ls="--", lw=0.8); ax.set_yticks([]); ax.set_xlim(-0.5, 42); ax.set_xlabel("Test false-dismissal rate of unstable cases / %"); lab(ax, "a")
    ax.spines[["left"]].set_visible(False)
    ax = axs[1]; fa = cl["False alarm by max. separation of stable cases"]
    labs = ["< 120°", "120–170°", "≥ 170°\n(marginal)"]; v = [100 * r[2] for r in fa]; ci = np.array([[100 * (r[2] - r[3][0]), 100 * (r[3][1] - r[2])] for r in fa]).T
    ax.bar(range(3), v, color=[C["sky"], C["sky"], C["verm"]], width=0.6); ax.errorbar(range(3), v, yerr=ci, fmt="none", color="black", capsize=2.5, lw=0.9)
    for i, r in enumerate(fa): ax.text(i, v[i] + ci[1][i] + 1.5, f"{v[i]:.0f}%\n(n={r[1]})", ha="center", fontsize=6.3)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=6.5); ax.set_ylabel("Test false-alarm rate of stable cases / %"); ax.set_xlabel("Max. angle separation of the stable case"); ax.set_ylim(0, 58); lab(ax, "b")
    fig.tight_layout(w_pad=1.0); fig.subplots_adjust(left=0.30); save(fig, "Fig6")

def fig_robust():
    P = pickle.load(open("robust_all.pkl", "rb")); specs = [k for k in P[0] if k != "clean"]
    nm = {("noise", 1.0): "Noise 1×", ("noise", 3.0): "Noise 3×", ("dropout", 0.05): "Dropout 5%", ("dropout", 0.2): "Dropout 20%", ("pmu_loss", 0.1): "PMU loss 10%", ("pmu_loss", 0.3): "PMU loss 30%", ("skew", 2): "Skew ≤2", ("skew", 4): "Skew ≤4"}
    m = lambda f: np.mean([f(P[r]) for r in P])
    fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 62 * MM)); x = np.arange(len(specs)); w = 0.27
    for j, (k, lb, col) in enumerate((("mismatch", "Calibrated on clean data", C["black"]), ("matched", "Calibrated on degraded data", C["sky"]), ("gate_gov", "Clean calibration + residual gate", C["orange"]))):
        axs[0].bar(x + (j - 1) * w, [100 * m(lambda r: r[s][k]["far"]) for s in specs], w * 0.92, color=col, label=lb)
    axs[0].axhline(100 * m(lambda r: r["clean"]["far"]), color="grey", ls=":", lw=0.8)
    axs[0].set_xticks(x); axs[0].set_xticklabels([nm[s] for s in specs], rotation=35, ha="right", fontsize=6.2); axs[0].set_ylabel("False-alarm rate / %"); axs[0].legend(fontsize=6, loc="upper left"); lab(axs[0], "a")
    for j, (k, lb, col) in enumerate((("const", "Constant $P_m$", C["grey"]), ("droop", "Full droop gain", C["sky"]), ("gov", "Governor-aware (this work)", C["verm"]))):
        axs[1].bar(x + (j - 1) * w, [m(lambda r: r[s]["auc_" + k][-1]) for s in specs], w * 0.92, color=col, label=lb)
    axs[1].set_ylim(0.4, 1.16); axs[1].axhline(0.5, color="black", ls="--", lw=0.6); axs[1].set_xticks(x); axs[1].set_xticklabels([nm[s] for s in specs], rotation=35, ha="right", fontsize=6.2)
    axs[1].set_ylabel("AUROC (150 ms)"); axs[1].legend(fontsize=6, loc="upper left", ncol=3, columnspacing=0.8, handlelength=1.2); lab(axs[1], "b"); fig.tight_layout(w_pad=1.5); save(fig, "Fig8")

def fig_phys():
    P = pickle.load(open("phys_all.pkl", "rb")); reps = sorted(P["rep"]); kinds = P["kinds"]
    fig, axs = plt.subplots(1, 3, figsize=(174 * MM, 58 * MM)); x = np.arange(len(kinds))
    def stat(f): v = np.array([[f(P["rep"][r][k]) for r in reps if k in P["rep"][r]] for k in kinds], float); return v
    acc = stat(lambda d: d["fixed"][3]["acc"]); far = stat(lambda d: d["grace"]["far"].mean()); t = stat(lambda d: d["grace"]["t_mean"].mean())
    for a, v, yl, sc in zip(axs, (acc, far, t), ("Accuracy at 150 ms", "GRACE false-alarm rate / %", "GRACE decision time / ms"), (1, 100, 1)):
        v = v * sc; cols = [C["black"] if k in ("DD", "MT") else (C["verm"] if k in ("PI", "PI-pcgrad", "PI-long") else C["sky"]) for k in kinds]
        a.bar(x, v.mean(1), color=cols, width=0.7); rs = np.random.RandomState(0)
        for i in range(len(kinds)): a.scatter(i + rs.uniform(-0.18, 0.18, v.shape[1]), v[i], s=5, color="white", edgecolor="black", lw=0.4, zorder=3)
        a.set_xticks(x); a.set_xticklabels(kinds, rotation=45, ha="right", fontsize=6); a.set_ylabel(yl)
    axs[0].set_ylim(0.9, 1.0)
    for a, s in zip(axs, "abc"): lab(a, s)
    fig.tight_layout(w_pad=1.2); save(fig, "Fig9")


def fig_data():
    from lib import Ctx
    c = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < 3600, gov=True)
    fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 56 * MM), gridspec_kw=dict(width_ratios=[1.35, 1]))
    a = axs[0]; y = c.y; tsi = np.clip(c.tsi, -0.2, None)
    a.scatter(1000 * c.tau[~y], tsi[~y], s=4, facecolors="none", edgecolors=C["blue"], lw=0.4, label="stable")
    a.scatter(1000 * c.tau[y], tsi[y], s=5, marker="x", color=C["verm"], lw=0.5, label="unstable")
    a.axhline(0, color="black", ls=":", lw=0.7); a.set_xlabel(r"Fault duration $\tau$ / ms"); a.set_ylabel(r"Transient stability index $\eta$"); a.legend(loc="center left", fontsize=6.5); lab(a, "a")
    a = axs[1]; edges = np.arange(0.80, 1.201, 0.05); idx = np.digitize(c.lam, edges) - 1
    sh = np.array([c.y[idx == i].mean() for i in range(len(edges) - 1)]); ctr = edges[:-1] + 0.025
    cols = [C["blue"] if e < 1.04 else (C["orange"] if e < 1.10 else C["green"]) for e in edges[:-1]]
    a.bar(ctr, sh, 0.045, color=cols, edgecolor="black", lw=0.5); a.axvline(1.04, color="black", ls="--", lw=0.7); a.axvline(1.10, color="black", ls="--", lw=0.7)
    for x, t in ((0.92, "S3 train"), (1.07, "cal."), (1.155, "test")): a.text(x, 0.43, t, ha="center", fontsize=6.5)
    a.set_ylim(0, 0.48); a.set_xlabel(r"Loading factor $\lambda$"); a.set_ylabel("Share unstable"); lab(a, "b")
    fig.tight_layout(w_pad=1.2); save(fig, "Fig2")

def fig_sys():
    from report_stats import per_rep, boot_ci
    systems = [("IEEE 39-bus\n(10 machines)", "stats_ieee39.pkl", 0.05), ("Kundur\n(4 machines)", "stats_kundur.pkl", 0.05), ("NPCC\n(48 machines)", "stats_npcc3.pkl", 0.05), ("WECC\n(29 machines)", "stats_wecc.pkl", 0.10)]
    fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 62 * MM)); w = 0.27
    cases = [("A", "crc", "Protocol A (exchangeable)", C["blue"]), ("B", "crc", "Protocol B (line-disjoint)", C["verm"]), ("B", "naive", "Calibrated on training lines", C["grey"])]
    for j, (pr, m, lb, col) in enumerate(cases):
        fd, fa, lo, hi = [], [], [], []
        for _, f, a in systems:
            outs = pickle.load(open(f, "rb"))["outs"]; k = (pr, m, a)
            v = 100 * per_rep(outs, k, "fdr"); ci = boot_ci(v) if len(v) > 1 else (v.mean(), v.mean())
            fd.append(v.mean()); lo.append(v.mean() - ci[0]); hi.append(ci[1] - v.mean()); fa.append(100 * per_rep(outs, k, "far").mean())
        x = np.arange(len(systems)) + (j - 1) * w
        axs[0].bar(x, fd, w * 0.92, color=col, label=lb); axs[0].errorbar(x, fd, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)], fmt="none", color="black", capsize=1.8, lw=0.7)
        axs[1].bar(x, fa, w * 0.92, color=col)
    for i, (_, _, a) in enumerate(systems): axs[0].hlines(100 * a, i - 0.42, i + 0.42, color="black", ls="--", lw=0.8)
    for a in axs: a.set_xticks(range(len(systems))); a.set_xticklabels([s[0] for s in systems], fontsize=6.5)
    axs[0].set_ylabel("Mean test false-dismissal rate / %"); axs[1].set_ylabel("Mean test false-alarm rate / %"); axs[0].legend(fontsize=6, loc="upper left"); axs[0].set_ylim(0, 36)
    axs[0].text(3.43, 10.4, r"$\alpha$=10 %", fontsize=6, ha="right", va="bottom"); axs[0].text(2.45, 5.3, r"$\alpha$=5 %", fontsize=6, ha="right", va="bottom")
    lab(axs[0], "a"); lab(axs[1], "b"); fig.tight_layout(w_pad=1.5); save(fig, "Fig_sys")

if __name__ == "__main__":
    import sys
    for f in sys.argv[1:] or ["shift", "fail", "robust", "phys"]: globals()["fig_" + f]()
