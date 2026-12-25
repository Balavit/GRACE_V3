"""Tabulate the additional experiments (S16 of the supplement) from the result pickles; prints LaTeX to s16_tables.tex and a JSON of the headline numbers."""
import pickle, numpy as np, json, sys
out = {}; L = []
P = lambda f: pickle.load(open(f, "rb"))
sd = lambda v: np.std(v, ddof=1)
def pm(v, s=100, d=1): v = np.asarray(v) * s; return "%.*f $\\pm$ %.*f" % (d, v.mean(), d, sd(v))
# ---- (a) baselines
a = P("stats_ieee39r.pkl"); b2 = P("baselines2_results.pkl")
g = {f: [np.mean(a["outs"][r]["res"][("A", "crc", 0.05)][f]) for r in range(8)] for f in ("fdr", "far", "t_mean")}
L.append("\\begin{table}[!t]\n\\caption{Two further time-adaptive baselines (our reimplementations, not the original code) against GRACE ($\\alpha=5$\\%), Protocol A, 8 partitions $\\times$ 100 splits. Mean $\\pm$ SD over partitions.}\\label{tab:S16a}\n\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lrrr}\n\\toprule\nMethod & FDR / \\% & FAR / \\% & Time / ms \\\\\n\\midrule")
L.append("GRACE (CRC) & %s & %s & %s \\\\" % (pm(g["fdr"]), pm(g["far"]), pm(g["t_mean"], 1)))
names = {"lstm_fixed": "LSTM-conf after [10], $\\theta=0.9$", "lstm_tuned": "LSTM-conf, $\\theta$ tuned", "ts_fixed": "Trust score after [12], $\\tau=1.5$", "ts_tuned": "Trust score, $\\tau$ tuned"}
out["baselines"] = {"grace": {k: float(np.mean(v)) for k, v in g.items()}}
for k, nme in names.items():
    v = b2[(k, 0.05)]; x = {f: np.array(v[f]).reshape(8, 100).mean(1) for f in ("fdr", "far", "t_mean")}
    L.append("%s & %s & %s & %s \\\\" % (nme, pm(x["fdr"]), pm(x["far"]), pm(x["t_mean"], 1))); out["baselines"][k] = {f: [float(x[f].mean()), float(sd(x[f]))] for f in x}
L.append("\\bottomrule\n\\end{tabular}\n\\end{table}")
# ---- (b) 30 frames/s
f = P("fps30_results.pkl"); n = len(f)
ac = np.array([f[r]["acc"] for r in f]); ev = {k: np.array([np.mean([e[k] for e in f[r]["ev"]]) for r in f]) for k in ("fdr", "far", "t_mean", "und")}
out["fps30"] = {"acc": ac.mean(0).tolist(), **{k: [float(v.mean()), float(sd(v))] for k, v in ev.items()}, "reps": n}
L.append("\\begin{table}[!t]\n\\caption{Reporting rate. GRACE ($\\alpha=5$\\%%, Protocol A, %d partitions $\\times$ 100 splits) with 100 frames/s and with 30 frames/s (every third sample). Mean $\\pm$ SD over partitions.}\\label{tab:S16b}\n\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lrrrr}\n\\toprule\nReporting & FDR / \\%% & FAR / \\%% & Time / ms & Undecided / \\%% \\\\\n\\midrule" % n)
L.append("100 frames/s (30, 60, 100, 150 ms) & %s & %s & %s & -- \\\\" % (pm(g["fdr"]), pm(g["far"]), pm(g["t_mean"], 1)))
L.append("30 frames/s (33, 67, 100, 133 ms) & %s & %s & %s & %s \\\\" % (pm(ev["fdr"]), pm(ev["far"]), pm(ev["t_mean"], 1), pm(ev["und"])))
L.append("\\bottomrule\n\\end{tabular}\n\\end{table}\nAccuracy of the fixed-sign rule on the unseen lines at the four 30 frames/s instants: " + ", ".join("%.3f" % x for x in ac.mean(0)) + ".")
# ---- (c) gate
d = P("gate_recal_results.pkl"); specs = ["nominal_noise", ("noise", 3.0), ("dropout", 0.05), ("dropout", 0.2), ("pmu_loss", 0.1), ("pmu_loss", 0.3), ("skew", 2), ("skew", 4)]
lab = {"nominal_noise": "nominal noise only", ("noise", 3.0): "noise $\\times3$", ("dropout", 0.05): "frame loss 5\\%", ("dropout", 0.2): "frame loss 20\\%", ("pmu_loss", 0.1): "PMU loss 10\\%", ("pmu_loss", 0.3): "PMU loss 30\\%", ("skew", 2): "skew $\\le$2 frames", ("skew", 4): "skew $\\le$4 frames"}
L.append("\\begin{table}[!t]\n\\caption{Residual gate (governor-aware residual, per-instant 99th percentile threshold) set on clean windows or on windows carrying the nominal PMU noise. FDR / FAR in \\%%, share of cases flagged in \\%%, %d partitions; degradations are added to nominal noise. AUROC: corrupted against nominal-noise windows at 150 ms.}\\label{tab:S16c}\n\\centering\\scriptsize\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n & \\multicolumn{2}{c}{No gate} & \\multicolumn{3}{c}{Gate set on clean} & \\multicolumn{3}{c}{Gate set on noisy} & \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\nCondition & FDR & FAR & FDR & FAR & flag & FDR & FAR & flag & AUROC \\\\\n\\midrule" % len(d))
out["gate"] = {}
for k in specs:
    G = lambda fn: float(np.mean([fn(d[r][k]) for r in d]))
    u = lambda v: 100 * G(lambda e: e["ungated"][v]); c = lambda v: 100 * G(lambda e: e["gov"]["gate_cleancal"][v]); nz = lambda v: 100 * G(lambda e: e["gov"]["gate_noisycal"][v])
    auc = "--" if k == "nominal_noise" else "%.2f" % G(lambda e: e["gov"]["auc_noisyref"][-1])
    row = [u("fdr"), u("far"), c("fdr"), c("far"), c("flagged"), nz("fdr"), nz("far"), nz("flagged")]
    if k == "nominal_noise": row[4] = 100 * G(lambda e: e["gov"]["gate_cleancal"]["flagged"]); row[7] = 100 * G(lambda e: e["gov"]["gate_noisycal"]["flagged"])
    L.append("%s & %s & %s \\\\" % (lab[k], " & ".join("%.1f" % x for x in row), auc)); out["gate"][str(k)] = row + [auc]
L.append("\\bottomrule\n\\end{tabular}\n\\end{table}")
# ---- (d) G10
gg = P("stats_g10.pkl")
L.append("\\begin{table}[!t]\n\\caption{Labels and margin targets recomputed with the equivalent machine G10 excluded from the separation criterion, against the original labels (40 partitions, $\\alpha=5$\\%). Mean $\\pm$ SD over partitions.}\\label{tab:S16d}\n\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{llrrr}\n\\toprule\nProtocol & Labels & FDR / \\% & FAR / \\% & Time / ms \\\\\n\\midrule")
out["g10"] = {}
for pr in ("A", "B"):
    for nme, dd in (("original", a), ("G10 excluded", gg)):
        r = {fl: [np.mean(o["res"][(pr, "crc", 0.05)][fl]) for o in dd["outs"][:40]] for fl in ("fdr", "far", "t_mean")}
        L.append("%s & %s & %s & %s & %s \\\\" % (pr, nme, pm(r["fdr"]), pm(r["far"]), pm(r["t_mean"], 1))); out["g10"][pr + nme] = {k: float(np.mean(v)) for k, v in r.items()}
L.append("\\bottomrule\n\\end{tabular}\n\\end{table}")
# ---- (e) realistic clearing times
try:
    rr = P("stats_real.pkl"); L.append("\\begin{table}[!t]\n\\caption{Realistic clearing times (3--6 cycles, 85\\%; 8--18 cycles otherwise), 1,200 contingencies of which 1,188 are usable, 41 unstable ($\\alpha=5$\\%, 40 partitions). Mean $\\pm$ SD over partitions.}\\label{tab:S16e}\n\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lrrrrr}\n\\toprule\nProtocol & $\\alpha$ / \\% & FDR / \\% & FAR / \\% & Time / ms & Undecided / \\% \\\\\n\\midrule")
    out["real"] = {}
    for pr in ("A", "B"):
        for al in (0.05, 0.1, 0.2):
            r = {fl: [np.mean(o["res"][(pr, "crc", al)][fl]) for o in rr["outs"]] for fl in ("fdr", "far", "t_mean", "und")}
            L.append("%s & %d & %s & %s & %s & %s \\\\" % (pr, round(al * 100), pm(r["fdr"]), pm(r["far"]), pm(r["t_mean"], 1), pm(r["und"]))); out["real"][pr + str(al)] = {k: [float(np.mean(v)), float(sd(v))] for k, v in r.items()}
    L.append("\\bottomrule\n\\end{tabular}\n\\end{table}")
except FileNotFoundError: print("stats_real.pkl not ready")
# ---- (f) lambda sweep
try:
    lam = P("lambda_sweep_results.pkl"); R = lam["rep"]; nr = len(R)
    L.append("\\begin{table}[!t]\n\\caption{Sweep of the physics weight $\\lambda_{phys}=0.01\\beta_{p}$ of the soft-penalty variant on the full data, %d partitions (Protocol A, $\\alpha=5$\\%%). $r_{B}$: RMS swing residual at 100 ms (PI input scaling). Mean $\\pm$ SD over partitions.}\\label{tab:S16f}\n\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{rrrrrr}\n\\toprule\n$\\lambda_{phys}$ & Acc.\\ 150 ms & $r_{B}$ & GRACE FDR / \\%% & FAR / \\%% & Time / ms \\\\\n\\midrule" % nr)
    out["lambda"] = {}
    for bb, lp in zip(lam["betas"], lam["lam_phys"]):
        acc = [R[r][bb]["fixed"][3]["acc"] for r in R]; rb = [R[r][bb]["phys"]["rB"] for r in R]
        fd = [np.mean(R[r][bb]["grace"]["fdr"]) for r in R]; fa = [np.mean(R[r][bb]["grace"]["far"]) for r in R]; tt = [np.mean(R[r][bb]["grace"]["t_mean"]) for r in R]
        L.append("%g & %.3f $\\pm$ %.3f & %.2f $\\pm$ %.2f & %s & %s & %s \\\\" % (lp, np.mean(acc), sd(acc), np.mean(rb), sd(rb), pm(fd), pm(fa), pm(tt, 1)))
        out["lambda"][str(lp)] = dict(acc=float(np.mean(acc)), rB=float(np.mean(rb)), fdr=float(np.mean(fd)), far=float(np.mean(fa)), t=float(np.mean(tt)), n=nr)
    L.append("\\bottomrule\n\\end{tabular}\n\\end{table}")
except FileNotFoundError: pass

# ---- (g) ANDES -> PowerFactory transfer
try:
    tr = P("transfer_results.pkl"); nt = len(tr)
    mm = lambda key, fl: np.array([np.mean([e[fl] for e in tr[r][key]]) for r in tr])
    L.append("\\begin{table}[!t]\n\\caption{Transfer from ANDES to PowerFactory without retraining (%d partitions $\\times$ 20 splits, $\\alpha=5$\\%%). Mean $\\pm$ SD over partitions. AUROC of the margin at the four instants (30, 60, 100, 140 ms).}\\label{tab:S16g}\n\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lrrr}\n\\toprule\nEvaluation & FDR / \\%% & FAR / \\%% & Time / ms \\\\\n\\midrule" % nt)
    out["transfer"] = {}
    for key, nme in (("andes_heldout", "ANDES, unseen lines (reference)"), ("frozen", "PowerFactory, ANDES thresholds"), ("recal", "PowerFactory, recalibrated on half")):
        L.append("%s & %s & %s & %s \\\\" % (nme, pm(mm(key, "fdr")), pm(mm(key, "far")), pm(mm(key, "t_mean"), 1))); out["transfer"][key] = {f: [float(mm(key, f).mean()), float(sd(mm(key, f)))] for f in ("fdr", "far", "t_mean")}
    aa = np.array([tr[r]["auc_andes"] for r in tr]); ap = np.array([tr[r]["auc_pf"] for r in tr])
    L.append("AUROC, ANDES unseen lines & \\multicolumn{3}{r}{" + ", ".join("%.3f" % x for x in aa.mean(0)) + "} \\\\")
    L.append("AUROC, PowerFactory & \\multicolumn{3}{r}{" + ", ".join("%.3f" % x for x in ap.mean(0)) + "} \\\\")
    out["transfer"]["auc_andes"] = aa.mean(0).tolist(); out["transfer"]["auc_pf"] = ap.mean(0).tolist(); out["transfer"]["frozen_fdr_by_partition"] = mm("frozen", "fdr").tolist()
    L.append("\\bottomrule\n\\end{tabular}\n\\end{table}")
except FileNotFoundError: pass
open("s16_tables.tex", "w").write("\n\n".join(L)); json.dump(out, open("s16_numbers.json", "w"), indent=1); print("\n".join(L))
