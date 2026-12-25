"""Disaggregated failure analysis (Reviewer comments 8, 9) from the stored margins of the repeated-pipeline run.
For every repetition (own predictor, own line partition) 100 random 50/50 splits of the unseen pool are drawn (Protocol A);
per-case outcomes are accumulated, then aggregated by instability type, stability margin and observable group.
Also evaluates group-conditional (Mondrian) calibration over observable groups (fault-clearing-time terciles, loading terciles).
usage: python exp_fail.py <stats pkl> <idmax>
"""
import sys, pickle, numpy as np
from lib import *
import crc
from attrs import attributes

def terciles(x): return np.digitize(x, np.quantile(x, [1 / 3, 2 / 3]))

def main(pkl, idmax):
    P = pickle.load(open(pkl, "rb")); outs = P["outs"]
    ctx = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < idmax, gov=True)
    A = [attributes(r) for r in ctx.R]
    n = ctx.n; y = ctx.y; alpha = 0.05
    tau_g = terciles(ctx.tau); lam_g = terciles(ctx.lam); both_g = tau_g * 3 + lam_g
    acc = {k: dict(dism=np.zeros(n), alarm=np.zeros(n), cnt=np.zeros(n), tsum=np.zeros(n)) for k in ("crc", "mond_tau", "mond_lam", "mond_both", "pac")}
    overall = {k: [] for k in acc}
    for o in outs:
        Mk, S, pool = o["Mk"].astype(float), o["S"], o["pool"]; rs = np.random.RandomState(5000 + o["rep"])
        for _ in range(100):
            pp = rs.permutation(pool); cal, te = pp[:len(pp) // 2], pp[len(pp) // 2:]
            for k in acc:
                if k == "crc": ths, thu = crc.calibrate(Mk[cal], S, y[cal], alpha, 0.05); dec, step, _ = crc.decide(Mk[te], S, ths, thu)
                elif k == "pac": ths, thu = crc.calibrate(Mk[cal], S, y[cal], alpha, 0.05, mode="pac"); dec, step, _ = crc.decide(Mk[te], S, ths, thu)
                else:
                    g = {"mond_tau": tau_g, "mond_lam": lam_g, "mond_both": both_g}[k]
                    th, thu = crc.calibrate_groups(Mk[cal], S, y[cal], g[cal], alpha, 0.05)
                    ths_te = np.array([th.get(gg, np.inf) for gg in g[te]])
                    dec = np.ones(len(te), int); step = np.full(len(te), 3); und = np.ones(len(te), bool)
                    for kk in range(4):
                        op = und.copy(); st = op & (Mk[te, kk] - ths_te * S[kk] > 0); un = op & ~st & (Mk[te, kk] + thu * S[kk] < 0)
                        dec[st] = 0; dec[un] = 1; step[st | un] = kk; und[st | un] = False
                a_ = acc[k]; a_["dism"][te] += (dec == 0) & y[te]; a_["alarm"][te] += (dec == 1) & ~y[te]; a_["cnt"][te] += 1; a_["tsum"][te] += np.array(WINDOWS)[step] * 10.0
                overall[k].append(((dec == 0) & y[te]).sum() / y[te].sum())
        print("rep", o["rep"], flush=True)
    res = dict(acc=acc, overall={k: np.array(v) for k, v in overall.items()},
               attr=dict(t_loss=np.array([a["t_loss"] for a in A]), n_crit=np.array([a["n_crit"] for a in A]), dmax=np.array([a["dmax"] for a in A]),
                         crit=[a["crit"] for a in A], multiswing=np.array([a["multiswing"] for a in A])),
               y=y, line=ctx.line, tau=ctx.tau, lam=ctx.lam, tsi=ctx.tsi, fbus=ctx.DS[WINDOWS[0]]["fbus"])
    pickle.dump(res, open("fail_results.pkl", "wb"))

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
