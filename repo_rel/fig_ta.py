import pickle, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
MM = 1/25.4
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7, "legend.frameon": False,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic"})
STY = {"GB": dict(color="0.55", ls=":", marker="s"), "DD": dict(color="0.4", ls="--", marker="^"), "PI": dict(color="black", ls="-", marker="D")}
TA = pickle.load(open("results_all.pkl", "rb"))["TA"]
def lab(ax, s): ax.text(-0.2, 1.04, s, transform=ax.transAxes, fontsize=9, weight="bold")
fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 56 * MM))
ax = axs[0]; data, labels = [], []
for name, lbl in (("DD", "DD net"), ("PI", "PI net"), ("GB", "GB")):
    for mode, ml in (("naive", "naive"), ("disjoint", "loc.-disj.")):
        data.append(TA[("S2", mode, name, 0.05)]["fdr_all"]); labels.append(f"{lbl}\n{ml}")
bp = ax.boxplot(data, widths=0.55, patch_artist=True, medianprops=dict(color="black"), flierprops=dict(marker=".", ms=2))
for j, b in enumerate(bp["boxes"]): b.set_facecolor("0.85" if j % 2 == 0 else "white")
ax.axhline(0.05, color="black", ls="--", lw=0.8); ax.text(6.45, 0.06, "$\\alpha$", fontsize=8)
ax.set_xticks(range(1, 7)); ax.set_xticklabels(labels, fontsize=6.5); ax.set_ylabel("Test false-dismissal rate"); lab(ax, "a")
ax = axs[1]; al = [0.05, 0.10, 0.15, 0.20]
for name, lbl, st in (("DD", "GRACE (DD)", STY["PI"]), ("PI", "GRACE (PI)", STY["DD"]), ("GB", "GRACE (GB)", STY["GB"]), ("DD-150", "GRACE (DD), 150 ms only", dict(color="0.5", ls="-", marker="v"))):
    ax.plot([TA[("S2", "disjoint", name, a)]["fdr"][0] for a in al], [TA[("S2", "disjoint", name, a)]["far"][0] for a in al], ms=3.5, mfc="white", label=lbl, **st)
tc = TA[("S2", "TA-Cons")]; ax.plot(tc["fdr"][0], tc["far"][0], "*", ms=8, color="black", label="TA-Cons")
ax.set_xlim(0, 0.23); ax.set_xlabel("Mean test false-dismissal rate"); ax.set_ylabel("Mean test false-alarm rate"); ax.legend(loc="upper right"); lab(ax, "b")
fig.tight_layout(w_pad=2); fig.savefig("paper/Fig5.png", dpi=600, bbox_inches="tight", facecolor="white"); fig.savefig("figs/Fig5_final.pdf", bbox_inches="tight")
# Fig 6 (decision time) with GRACE labels
fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 52 * MM))
for j, (key, yl) in enumerate((("t_mean", "Mean decision time / ms"), ("und", "Undecided at 150 ms (alarmed) / %"))):
    ax = axs[j]
    for name, lbl, st in (("DD", "GRACE (DD)", STY["PI"]), ("PI", "GRACE (PI)", STY["DD"]), ("GB", "GRACE (GB)", STY["GB"])):
        f = 100 if key == "und" else 1
        ax.plot(al, [f * TA[("S2", "disjoint", name, a)][key][0] for a in al], ms=3.5, mfc="white", label=lbl, **st)
    ax.set_xlabel("Target $\\alpha$"); ax.set_ylabel(yl); lab(ax, "ab"[j])
axs[0].axhline(tc["t_mean"][0], color="black", ls=":", lw=0.8); axs[0].text(0.2, tc["t_mean"][0] + 2, "TA-Cons", ha="right", fontsize=7)
axs[0].legend(loc="upper right"); fig.tight_layout(w_pad=2); fig.savefig("paper/Fig6.png", dpi=600, bbox_inches="tight", facecolor="white")
