"""Figures and tables for the repeated-pipeline results (guarantee evidence and comparison with baselines)."""
import pickle, numpy as np, sys, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report_stats import summarize_method, boot_ci, paired, per_rep
MM = 1 / 25.4
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7, "legend.frameon": False,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic"})
C = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", blue="#0072B2", verm="#D55E00", purple="#CC79A7", grey="#7F7F7F")
def lab(ax, s): ax.text(-0.16, 1.05, s, transform=ax.transAxes, fontsize=9, weight="bold")
def save(fig, n): fig.savefig(f"figs/{n}.png", dpi=400, bbox_inches="tight", facecolor="white"); fig.savefig(f"figs/{n}.pdf", bbox_inches="tight"); plt.close(fig)

def fig_guarantee(outs, name="Fig3"):
    """(a) per-partition mean FDR for several calibration rules, (b) share of splits whose realised FDR exceeds alpha."""
    items = [("A", "crc", "CRC"), ("A", "pac", "PAC"), ("A", "emp", "empirical"), ("A", "marginal", "marginal"), ("B", "crc", "CRC"), ("B", "pac", "PAC"), ("B", "naive", "naive")]
    fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 62 * MM), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axs[0]; rs = np.random.RandomState(0)
    for j, (pr, m, lb) in enumerate(items):
        v = 100 * per_rep(outs, (pr, m, 0.05), "fdr"); x = j + (0 if j < 4 else 0.6)
        ax.scatter(x + rs.uniform(-0.18, 0.18, len(v)), v, s=7, color=C["blue"] if pr == "A" else C["verm"], alpha=0.6, lw=0)
        mu = v.mean(); ci = boot_ci(v); ax.errorbar(x, mu, yerr=[[mu - ci[0]], [ci[1] - mu]], color="black", capsize=2.5, lw=1.0, marker="D", ms=3.5, mfc="white")
    ax.axhline(5, color="black", ls="--", lw=0.8); ax.text(1.0, 5.3, r"$\alpha$", fontsize=8, transform=ax.get_yaxis_transform(), ha="right")
    ax.set_xticks([j + (0 if j < 4 else 0.6) for j in range(len(items))]); ax.set_xticklabels([f"{lb}" for _, _, lb in items], fontsize=6.8, rotation=0)
    ax.text(1.5, ax.get_ylim()[1] * 0.97, "Protocol A", ha="center", fontsize=7, color=C["blue"]); ax.text(5.6, ax.get_ylim()[1] * 0.97, "Protocol B", ha="center", fontsize=7, color=C["verm"])
    ax.set_ylabel("Mean test false-dismissal rate\nper partition / %"); lab(ax, "a")
    ax = axs[1]
    vals = [100 * np.mean(np.concatenate([o["res"][(pr, m, 0.05)]["fdr"] for o in outs]) > 0.05 + 1e-12) for pr, m, _ in items]
    cols = [C["blue"]] * 4 + [C["verm"]] * 3
    ax.barh(range(len(items))[::-1], vals, color=cols, height=0.62, alpha=0.85)
    for j, v in enumerate(vals): ax.text(v + 1, len(items) - 1 - j, f"{v:.0f}", va="center", fontsize=6.8)
    ax.set_yticks(range(len(items))[::-1]); ax.set_yticklabels([lb.replace("\n", " ") for _, _, lb in items], fontsize=6.3)
    ax.set_xlabel("Splits with test FDR $>\\alpha$ / %"); lab(ax, "b"); ax.set_xlim(0, 100)
    fig.tight_layout(w_pad=1.2); save(fig, name)

def fig_baselines(outs, name="Fig4"):
    """Operating characteristics on identical partitions and splits: FAR versus FDR and decision time versus FDR."""
    al = (0.05, 0.10, 0.15, 0.20); fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 60 * MM))
    bo = [o for o in outs if ("A", "ta_cons", 0.05) in o["res"]]
    def curve(m, outs_):
        pts = [(100 * per_rep(outs_, ("A", m, a), "fdr").mean(), 100 * per_rep(outs_, ("A", m, a), "far").mean(), per_rep(outs_, ("A", m, a), "t_mean").mean()) for a in al if all(("A", m, a) in o["res"] for o in outs_)]
        return np.array(pts)
    sty = {"crc": ("GRACE (DD) CRC", C["black"], "o", "-"), "pac": ("GRACE (DD) PAC", C["sky"], "v", "-"), "emp": ("DD, empirical quantile", C["orange"], "s", "--"),
           "fixed150": ("GRACE (DD), 150 ms only", C["grey"], "^", ":"), "grace_ens": ("GRACE (ensemble)", C["green"], "D", "-"), "ta_ens_emp": ("Ensemble, empirical", C["purple"], "P", "--"),
           "ta_cons_tuned": ("TA-Cons, tuned", C["verm"], "X", "--")}
    for m, (lb, col, mk, ls) in sty.items():
        c = curve(m, bo if m in ("grace_ens", "ta_ens_emp", "ta_cons_tuned") else bo)
        if len(c) == 0: continue
        axs[0].plot(c[:, 0], c[:, 1], color=col, marker=mk, ls=ls, ms=3.5, mfc="white", label=lb)
        axs[1].plot(c[:, 0], c[:, 2], color=col, marker=mk, ls=ls, ms=3.5, mfc="white")
    for ax_, j in ((axs[0], 1), (axs[1], 2)):
        v = [100 * per_rep(bo, ("A", "ta_cons", 0.05), "fdr").mean(), (100 * per_rep(bo, ("A", "ta_cons", 0.05), "far").mean(), per_rep(bo, ("A", "ta_cons", 0.05), "t_mean").mean())[j - 1]]
        ax_.plot(v[0], v[1], "*", ms=9, color=C["verm"], label="TA-Cons [9]")
        ax_.axvline(5, color="black", ls="--", lw=0.7)
    axs[0].set_xlabel("Mean test false-dismissal rate / %"); axs[0].set_ylabel("Mean test false-alarm rate / %"); axs[1].set_xlabel("Mean test false-dismissal rate / %"); axs[1].set_ylabel("Mean decision time / ms")
    axs[0].legend(loc="upper right", fontsize=6.3); lab(axs[0], "a"); lab(axs[1], "b"); fig.tight_layout(w_pad=1.5); save(fig, name)

def table_main(outs, alpha=0.05):
    rows = []
    names = {"crc": "GRACE (DD), CRC", "pac": "GRACE (DD), PAC ($\\delta=0.1$)", "emp": "DD, empirical quantile (no correction)", "marginal": "DD, marginal (not class-conditional) CRC",
             "fixed150": "GRACE (DD), 150 ms only", "naive": "GRACE (DD), calibrated on training lines", "cluster": "GRACE (DD), line-level CRC",
             "ta_cons": "TA-Cons [9]", "ta_cons_tuned": "TA-Cons, class weights tuned on calibration data", "ta_ens_emp": "Deep ensemble (5), empirical threshold", "grace_ens": "GRACE (ensemble mean and spread), CRC"}
    for proto in ("A", "B"):
        for m in names:
            s = summarize_method(outs, proto, m, alpha)
            if s: rows.append((proto, m, names[m], s))
    return rows

if __name__ == "__main__":
    P = pickle.load(open(sys.argv[1], "rb")); outs = P["outs"]
    fig_guarantee(outs); fig_baselines(outs)
    for proto, m, nm, s in table_main(outs):
        print(proto, nm, f"FDR {100*s['fdr']:.2f} [{100*s['fdr_ci'][0]:.2f},{100*s['fdr_ci'][1]:.2f}] FAR {100*s['far']:.2f} t {s['t']:.0f} und {100*s['und']:.1f} nU {s['n_unst']:.0f} miss {s['miss']:.1f} exceed {100*s['exceed']:.0f}% reps<=a {100*s['reps_ok']:.0f}% n_rep {s['n_rep']}")
