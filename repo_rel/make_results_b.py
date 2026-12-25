import numpy as np, pickle, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze import *
from make_results import MM, lab, save, STY, res, masks
O = pickle.load(open("results_partA.pkl", "rb"))
sp2 = res["S2"]["split"]; HL = np.array(sp2["heldout_lines"])
heldout = sel(sp2["heldout"]); naive2 = np.where(sel(sp2["cal_naive"]))[0]
def s2_disjoint(rs):
    cl = rs.choice(HL, 7, replace=False)
    cal = np.where(heldout & np.isin(line_all, cl))[0]; test = np.where(heldout & ~np.isin(line_all, cl))[0]
    return cal, test
def s2_naive(rs):
    cl = rs.choice(HL, 7, replace=False)
    return naive2, np.where(heldout & ~np.isin(line_all, cl))[0]
def last_only(Mk, S): return Mk[:, -1:], S[-1:]
TA = {}
cands = {"PI": margins(res["S2"], "PI", 0), "DD": margins(res["S2"], "DD", 0)}
gbM = gb_margins(res["S2"]); gtr = sel(sp2["train"])
cands["GB"] = (gbM, np.array([max(np.median(np.abs(gbM[gtr, k] - (0.5 - y_all[gtr]))), 0.01) for k in range(len(WINDOWS))]))
for a in (0.05, 0.10, 0.15, 0.20):
    for name, (Mk, S) in cands.items():
        TA[("S2", "disjoint", name, a)] = resplit_eval(Mk, S, s2_disjoint, a)
        if a == 0.05: TA[("S2", "naive", name, a)] = resplit_eval(Mk, S, s2_naive, a)
    Mk, S = cands["DD"]; Ml, Sl = last_only(Mk, S)
    TA[("S2", "disjoint", "DD-150", a)] = resplit_eval(Ml, Sl, s2_disjoint, a)
    TA[("S2", "disjoint", "DD-150", a)]["t_mean"] = (150.0, 0.0)
# seeds 1,2 for GRACE at alpha 0.05
for s in (1, 2):
    for kd in ("DD", "PI"):
        Mk, S = margins(res["S2"], kd, s); TA[("S2", "disjoint", f"{kd}-s{s}", 0.05)] = resplit_eval(Mk, S, s2_disjoint, 0.05)
# TA-Cons on the same test-line resplits
rs = np.random.RandomState(0); tac = []
for r in range(200):
    _, test = s2_disjoint(rs); m = np.zeros(len(ID), bool); m[test] = True; tac.append(ta_consistency(res["S2"], m))
TA[("S2", "TA-Cons")] = {k: (float(np.mean([t[k] for t in tac])), float(np.std([t[k] for t in tac]))) for k in tac[0]}
# S1 random
if "S1" in res:
    sp1 = res["S1"]["split"]; pool = np.where(sel(np.concatenate([sp1["cal"], sp1["test"]])))[0]
    def s1_fn(rs):
        p = rs.permutation(pool); h = len(p) // 2; return p[:h], p[h:]
    for kd in ("DD", "PI"):
        Mk, S = margins(res["S1"], kd, 0); TA[("S1", "random", kd, 0.05)] = resplit_eval(Mk, S, s1_fn, 0.05)
    rs = np.random.RandomState(0); tac = []
    for r in range(200):
        _, test = s1_fn(rs); m = np.zeros(len(ID), bool); m[test] = True; tac.append(ta_consistency(res["S1"], m))
    TA[("S1", "TA-Cons")] = {k: (float(np.mean([t[k] for t in tac])), float(np.std([t[k] for t in tac]))) for k in tac[0]}
# S3 operating-point shift
if "S3" in res:
    sp3 = res["S3"]["split"]; c3 = np.where(sel(sp3["cal"]))[0]; t3 = np.where(sel(sp3["test"]))[0]; n3 = np.where(sel(sp3["cal_naive"]))[0]
    def s3_shift(rs): return rs.choice(c3, int(.8 * len(c3)), replace=False), rs.choice(t3, int(.8 * len(t3)), replace=False)
    def s3_naive(rs): return rs.choice(n3, int(.8 * len(n3)), replace=False), rs.choice(t3, int(.8 * len(t3)), replace=False)
    for kd in ("DD", "PI"):
        Mk, S = margins(res["S3"], kd, 0)
        TA[("S3", "shift-aware", kd, 0.05)] = resplit_eval(Mk, S, s3_shift, 0.05)
        TA[("S3", "naive", kd, 0.05)] = resplit_eval(Mk, S, s3_naive, 0.05)
    rs = np.random.RandomState(0); tac = []
    for r in range(200):
        _, test = s3_shift(rs); m = np.zeros(len(ID), bool); m[test] = True; tac.append(ta_consistency(res["S3"], m))
    TA[("S3", "TA-Cons")] = {k: (float(np.mean([t[k] for t in tac])), float(np.std([t[k] for t in tac]))) for k in tac[0]}
O["TA"] = TA
# ---------- Fig 4: FDR distributions ----------
fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 56 * MM))
ax = axs[0]; data, labels = [], []
for name, lbl in (("DD", "DD net"), ("PI", "PI net"), ("GB", "GB")):
    for mode, ml in (("naive", "naive"), ("disjoint", "loc.-disj.")):
        data.append(TA[("S2", mode, name, 0.05)]["fdr_all"]); labels.append(f"{lbl}\n{ml}")
bp = ax.boxplot(data, widths=0.55, patch_artist=True, medianprops=dict(color="black"), flierprops=dict(marker=".", ms=2))
for j, b in enumerate(bp["boxes"]): b.set_facecolor("0.85" if j % 2 == 0 else "white")
ax.axhline(0.05, color="black", ls="--", lw=0.8); ax.text(6.45, 0.053, "$\\alpha$", fontsize=8)
ax.set_xticks(range(1, 7)); ax.set_xticklabels(labels, fontsize=6.5); ax.set_ylabel("Test false-dismissal rate"); lab(ax, "a")
ax = axs[1]; al = [0.05, 0.10, 0.15, 0.20]
for name, lbl, st in (("DD", "DD net + CRC", STY["PI"]), ("PI", "PI net + CRC", STY["DD"]), ("GB", "GB + CRC", STY["GB"]), ("DD-150", "DD net, 150 ms only", dict(color="0.5", ls="-", marker="v"))):
    ax.plot([TA[("S2", "disjoint", name, a)]["fdr"][0] for a in al], [TA[("S2", "disjoint", name, a)]["far"][0] for a in al], ms=3.5, mfc="white", label=lbl, **st)
tc = TA[("S2", "TA-Cons")]; ax.plot(tc["fdr"][0], tc["far"][0], "*", ms=8, color="black", label="TA-Cons [12]")
ax.plot([0, 0.2], [0, 0], alpha=0); ax.set_xlabel("Mean test false-dismissal rate"); ax.set_ylabel("Mean test false-alarm rate"); ax.legend(loc="upper right"); lab(ax, "b")
fig.tight_layout(w_pad=2); save(fig, "Fig4")
# ---------- Fig 5: decision time ----------
fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 52 * MM))
ax = axs[0]
for name, lbl, st in (("DD", "DD net + CRC", STY["PI"]), ("PI", "PI net + CRC", STY["DD"]), ("GB", "GB + CRC", STY["GB"])):
    ax.plot(al, [TA[("S2", "disjoint", name, a)]["t_mean"][0] for a in al], ms=3.5, mfc="white", label=lbl, **st)
ax.axhline(tc["t_mean"][0], color="black", ls=":", lw=0.8); ax.text(0.2, tc["t_mean"][0] + 2, "TA-Cons", ha="right", fontsize=7)
ax.set_xlabel("Target $\\alpha$"); ax.set_ylabel("Mean decision time / ms"); ax.legend(loc="upper right"); lab(ax, "a")
ax = axs[1]
for name, lbl, st in (("DD", "DD net + CRC", STY["PI"]), ("PI", "PI net + CRC", STY["DD"]), ("GB", "GB + CRC", STY["GB"])):
    ax.plot(al, [100 * TA[("S2", "disjoint", name, a)]["und"][0] for a in al], ms=3.5, mfc="white", label=lbl, **st)
ax.set_xlabel("Target $\\alpha$"); ax.set_ylabel("Undecided at 150 ms (alarmed) / %"); lab(ax, "b")
fig.tight_layout(w_pad=2); save(fig, "Fig5")
# ---------- Fig 6: forecast examples ----------
p_pi = align(res["S2"]["preds"][("PI", 10, 0)], "traj"); p_mt = align(res["S2"]["preds"][("MT", 10, 0)], "traj")
D10 = DS[10]; ho = np.where(heldout)[0]
cand_s = ho[(~y_all[ho]) & (D10["tsi"][ho] < 0.35)]; cand_u = ho[y_all[ho]]
fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 55 * MM))
for ax, cs, l, ttl in ((axs[0], cand_s, "a", "stable"), (axs[1], cand_u, "b", "unstable")):
    j = cs[0] if len(cs) else ho[0]
    g = int(np.argmax(np.abs(D10["Y"][j, :, :, 0]).max(0)[:9]))
    t_win = (np.arange(10) - 9) * 10; t_f = np.arange(exp.H + 1) * 10
    ax.plot(t_win, np.degrees(D10["X"][j, :, g, 0]), color="black", lw=1.6, label="measured window")
    msk = D10["mask"][j] > 0
    ax.plot(t_f[msk], np.degrees(D10["Y"][j, msk, g, 0]), color="black", lw=1.0, label="true future")
    ax.plot(t_f, np.degrees(p_pi[j, :, g, 0]), color="0.3", ls="--", label="PI forecast")
    ax.plot(t_f, np.degrees(p_mt[j, :, g, 0]), color="0.6", ls=":", lw=1.4, label="MT forecast")
    ax.set_xlabel("Time from decision instant ($t_c$ + 100 ms) / ms"); ax.set_ylabel(f"COI angle of G{g+1} / deg")
    ax.text(0.03, 0.92, f"{ttl}: $\\eta$ = {D10['tsi'][j]:.2f}, $\\hat{{\\eta}}$ = {align(res['S2']['preds'][('PI', 10, 0)])[j]:.2f}", transform=ax.transAxes, fontsize=7)
    lab(ax, l)
axs[0].legend(loc="lower right"); fig.tight_layout(w_pad=2); save(fig, "Fig6")
for k in ("S2U", "S2L", "S2F"):
    if k in res: O[k] = {str(kk): (fixed_metrics(align(v), masks["S2"]) if "m" in v else None) for kk, v in res[k]["preds"].items() if isinstance(v, dict) and "m" in v}
if "S2U" in res:
    pool = res["S2U"]["preds"][("pool_ids",)]; tmask = heldout & ~np.isin(ID, pool)
    O["S2U_test"] = {"PIU|" + str(W): fixed_metrics(align(res["S2U"]["preds"][("PIU", W, 0)]), tmask) for W in WINDOWS}
    O["S2U_ref"] = {"PI|" + str(W): fixed_metrics(align(res["S2"]["preds"][("PI", W, 0)]), tmask) for W in WINDOWS}
pickle.dump(O, open("results_all.pkl", "wb"))
print("saved")
