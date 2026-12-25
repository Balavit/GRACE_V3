import numpy as np, pickle, json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze import *
MM = 1 / 25.4
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7, "legend.frameon": False,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic"})
def lab(ax, s): ax.text(-0.2, 1.04, s, transform=ax.transAxes, fontsize=9, weight="bold")
def save(fig, n): fig.savefig(f"figs/{n}.png", dpi=600, bbox_inches="tight", facecolor="white"); fig.savefig(f"figs/{n}.pdf", bbox_inches="tight"); plt.close(fig)
STY = {"GB": dict(color="0.55", ls=":", marker="s"), "DD": dict(color="0.4", ls="--", marker="^"),
       "MT": dict(color="0.25", ls="-.", marker="o"), "PI": dict(color="black", ls="-", marker="D")}
res = {k: pickle.load(open(f"res_{k}.pkl", "rb")) for k in ("S1", "S2", "S3", "S2G", "S2U", "S2L", "S2F") if os.path.exists(f"res_{k}.pkl")}
O = {}
# ---------------- dataset statistics ----------------
taus = np.array([r["sc"]["tau"] for r in R]); lams = np.array([r["sc"]["lam"] for r in R])
rid = np.array([r["sc"]["id"] for r in R]); order = np.argsort(rid)
O["n"] = int(len(ID)); O["unstable_frac"] = float(y_all.mean()); O["n_sims_ok"] = len(R)
fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 55 * MM))
d0 = DS[WINDOWS[0]]
ax = axs[0]; st = ~y_all
ax.scatter(d0["tau"][st] * 1000, d0["tsi"][st], s=5, facecolors="none", edgecolors="0.45", lw=0.5, label="stable")
ax.scatter(d0["tau"][~st] * 1000, d0["tsi"][~st], s=6, marker="x", color="black", lw=0.6, label="unstable")
ax.axhline(0, color="black", lw=0.6, ls=":"); ax.set_xlabel("Fault duration $\\tau$ / ms"); ax.set_ylabel("Transient stability index $\\eta$"); ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.4)); lab(ax, "a")
ax = axs[1]
bins = np.linspace(0.8, 1.2, 9); c = 0.5 * (bins[1:] + bins[:-1])
fr = [y_all[(d0["lam"] >= a) & (d0["lam"] < b)].mean() for a, b in zip(bins[:-1], bins[1:])]
ax.bar(c, fr, width=0.045, color="0.8", edgecolor="black", lw=0.6)
for x0 in (1.04, 1.10): ax.axvline(x0, color="black", ls="--", lw=0.7)
ax.text(0.92, 0.9 * max(fr), "S3 train", ha="center", fontsize=7); ax.text(1.07, 0.9 * max(fr), "cal.", ha="center", fontsize=7); ax.text(1.15, 0.9 * max(fr), "test", ha="center", fontsize=7)
ax.set_xlabel("Loading factor $\\lambda$"); ax.set_ylabel("Share of unstable contingencies"); lab(ax, "b")
fig.tight_layout(w_pad=2); save(fig, "Fig2")
# ---------------- physics mismatch of true trajectories ----------------
from model import SwingNet
D10 = DS[10]; trn = sel(res["S2"]["split"]["train"])
Y, pm0, mask = D10["Y"][trn], D10["pm0"][trn], D10["mask"][trn]
m2 = (mask[:, 1:] * mask[:, :-1]).astype(bool)
rows = []
for name, K in (("swing only (P_m = P_e^0)", None), ("swing + full static droop", exp.Sn / (0.05 * 100)), ("swing + governor lead fraction (GRACE)", exp.K_GOV)):
    net = SwingNet(10, exp.H, exp.M, K)
    rA, rB = net.residual(Y, pm0)
    rows.append((name, float(np.sqrt((rB[m2] ** 2).mean())), float(np.sqrt((rB[m2] ** 2).mean(0)).min()), float(np.sqrt((rB[m2] ** 2).mean(0)).max())))
dP = Y[..., 2][:, 1:][m2]
O["phys_table"] = rows; O["dP_rms"] = float(np.sqrt((dP ** 2).mean())); O["rA_rms"] = float(np.sqrt((rA[m2] ** 2).mean()))
# ---------------- fixed-window metrics ----------------
def fixed_table(rk, test_mask, kinds, seeds):
    T = {}
    for kind in kinds:
        for W in WINDOWS:
            vals = []
            for s in seeds:
                key = (kind, W, s)
                if kind == "GB": key = ("GB", W, 0); m = 0.5 - align(rk["preds"][key], "p")
                else:
                    if key not in rk["preds"]: continue
                    m = align(rk["preds"][key])
                vals.append(fixed_metrics(m, test_mask))
                if kind == "GB": break
            if vals: T[(kind, W)] = {k: (float(np.mean([v[k] for v in vals])), float(np.std([v[k] for v in vals]))) for k in vals[0]}
    return T
masks = {}
if "S1" in res: masks["S1"] = sel(res["S1"]["split"]["test"])
masks["S2"] = sel(res["S2"]["split"]["heldout"])
if "S3" in res: masks["S3"] = sel(res["S3"]["split"]["test"])
O["fixed"] = {}
for sname, rk in res.items():
    if sname not in masks: continue
    seeds = [0, 1, 2] if sname == "S2" else [0]
    O["fixed"][sname] = {f"{k[0]}|{k[1]}": v for k, v in fixed_table(rk, masks[sname], ["GB", "DD", "MT", "PI"], seeds).items()}
if "S2G" in res:
    O["fixed"]["S2G"] = {f"{k[0]}|{k[1]}": v for k, v in fixed_table(res["S2G"], masks["S2"], ["PI0"], [0]).items()}
# Fig 3: S2 accuracy, FDR, MAE vs window
fig, axs = plt.subplots(1, 3, figsize=(174 * MM, 52 * MM)); F = O["fixed"]["S2"]
for kind, lbl in (("GB", "GB"), ("DD", "DD"), ("MT", "MT"), ("PI", "PI")):
    for j, met in enumerate(("acc", "fdr", "mae")):
        if kind == "GB" and met == "mae": continue
        mu = [F[f"{kind}|{W}"][met][0] for W in WINDOWS]; sd = [F[f"{kind}|{W}"][met][1] for W in WINDOWS]
        axs[j].errorbar(np.array(WINDOWS) * 10, mu, yerr=sd, ms=3.2, mfc="white", capsize=2, label=lbl, **STY[kind])
for ax, yl, l in zip(axs, ("Accuracy", "False-dismissal rate", "MAE of $\\hat{\\eta}$"), "abc"):
    ax.set_xlabel("Time after clearing / ms"); ax.set_ylabel(yl); lab(ax, l); ax.set_xticks([30, 60, 100, 150])
axs[0].legend(loc="center left", bbox_to_anchor=(0.0, 0.45), ncol=2); fig.tight_layout(w_pad=1.5); save(fig, "Fig3")
# ---------------- noise robustness (S2, seed 0) ----------------
O["noise"] = {}
for kind in ("DD", "MT", "PI"):
    for W in WINDOWS:
        p = res["S2"]["preds"][(kind, W, 0)]
        if p.get("m_noise") is not None:
            O["noise"][f"{kind}|{W}"] = dict(clean=fixed_metrics(align(p), masks["S2"]), noisy=fixed_metrics(align(p, "m_noise"), masks["S2"]))
# forecast physics consistency
O["forecast_phys"] = {k: res["S2"]["preds"][(k, 10, 0)]["phys"] for k in ("MT", "PI")}
O["true_res"] = res["S2"]["preds"][("PI", 10, 0)]["true_res"]
O["timing"] = {k: (res["S2"]["preds"][(k, 10, 0)]["ttrain"], res["S2"]["preds"][(k, 10, 0)]["tinf"]) for k in ("DD", "MT", "PI")}
O["timing"]["GB"] = (res["S2"]["preds"][("GB", 10, 0)]["ttrain"], None)
pickle.dump(O, open("results_partA.pkl", "wb"))
print(json.dumps({k: v for k, v in O.items() if k in ("n", "unstable_frac", "phys_table", "dP_rms", "rA_rms", "forecast_phys", "true_res", "timing")}, indent=1, default=str))
