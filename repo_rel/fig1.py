import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic"})
fig, ax = plt.subplots(figsize=(7.1, 3.6)); ax.set_xlim(0, 20); ax.set_ylim(0, 10); ax.axis("off")
def box(x, y, w, h, t, fc="white", ls="-", fs=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec="black", lw=0.8, ls=ls))
    ax.text(x, y, t, ha="center", va="center", fontsize=fs, linespacing=1.35, weight="bold" if bold else "normal")
def arr(p, q, ls="-"): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.8, color="black", ls=ls, shrinkA=0, shrinkB=0))
ax.text(0.2, 9.55, "(a) Offline training", fontsize=8.5, weight="bold")
ax.text(0.2, 4.35, "(b) Online time-adaptive decision", fontsize=8.5, weight="bold")
box(2.05, 7.4, 3.9, 2.5, "PMU data after clearing\n$\\tilde{\\delta}_i$, $\\Delta\\omega_i$, $\\Delta P_{e,i}$\n(COI frame, $W$ samples)\n+ pre-fault $P_{e,i}^{0}$", fs=6.8)
box(6.6, 7.4, 3.2, 2.4, "Shared trunk\n(MLP)", fc="0.93", bold=True)
arr((4.0, 7.4), (5.0, 7.4))
box(10.9, 8.55, 3.9, 1.2, "Margin head: $\\hat{\\eta}$ (TSI)")
box(10.9, 6.25, 3.9, 1.2, "Forecast head:\n$\\hat{\\delta},\\hat{\\omega},\\Delta\\hat{P}_e$ over 0.25 s")
arr((8.2, 8.0), (8.95, 8.45)); arr((8.2, 6.8), (8.95, 6.35))
box(16.6, 8.55, 6.2, 1.2, "$L_{\\eta}$: Huber loss on simulated TSI")
box(16.6, 6.25, 6.2, 2.2, "$L_{\\mathrm{phys}}$: governor-aware swing residual\n$M_i\\,\\dot{\\omega}_i + \\Delta P_{e,i} + K_i\\,\\Delta\\omega_i = 0$\n$\\dot{\\tilde{\\delta}}_i - \\omega_b(\\Delta\\omega_i - \\Delta\\omega_{\\mathrm{COI}}) = 0$\n+ $L_{\\mathrm{traj}}$ (forecast error)", fs=6.9)
arr((12.85, 8.55), (13.5, 8.55)); arr((12.85, 6.25), (13.5, 6.25))
ax.plot([0.2, 19.8], [4.75, 4.75], color="0.5", lw=0.6, ls=":")
xs = [2.0, 5.6, 9.2, 12.8]; lab = ["30 ms", "60 ms", "100 ms", "150 ms"]
for k, (x, l) in enumerate(zip(xs, lab)):
    box(x, 3.1, 3.0, 1.35, f"$t_c$ + {l}\n$\\hat{{\\eta}}_{k+1}$, scale $s_{k+1}$", fs=7)
    if k < 3: arr((x + 1.5, 3.1), (xs[k+1] - 1.5, 3.1))
    ax.text(x, 1.85, "wait" if k < 3 else "", ha="center", fontsize=6.5, style="italic", color="0.35")
box(17.2, 3.55, 4.9, 1.05, "Stable if $\\hat{\\eta}_k - \\hat{\\theta}_s s_k > 0$", fs=7)
box(17.2, 2.2, 4.9, 1.05, "Unstable if $\\hat{\\eta}_k + \\hat{\\theta}_u s_k < 0$", fs=7)
box(17.2, 0.85, 5.1, 1.0, "Undecided at 150 ms: alarm", fs=7, ls="--")
arr((14.3, 3.2), (14.75, 3.5)); arr((14.3, 3.0), (14.75, 2.3))
ax.text(17.2, 4.35, "rule checked at every step $k$", ha="center", fontsize=6.5, style="italic", color="0.35")
ax.text(8.6, 0.55, "$\\hat{\\theta}_s,\\hat{\\theta}_u$ from conformal risk control on location-disjoint calibration data:\n$\\mathbb{E}[\\mathrm{false\\ dismissal}] \\leq \\alpha$ (finite-sample)", ha="center", fontsize=7, style="italic")
fig.savefig("figs/Fig1.png", dpi=600, bbox_inches="tight", facecolor="white"); fig.savefig("figs/Fig1.pdf", bbox_inches="tight")
