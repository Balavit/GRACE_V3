"""Distribution-shift experiments (Reviewer comments 1 and 3).

The predictor is trained on base-distribution contingencies on the training lines and calibrated on base-distribution
contingencies on unseen lines (Protocol A).  It is then deployed on contingencies from shifted distributions
(re-dispatch, N-1 topology, longer clearing, resistive faults, operations-like ensemble), always on unseen lines.
Remedies: (i) none, (ii) weighted CRC with an estimated covariate density ratio, (iii) recalibration with m labelled shifted cases.
usage: python exp_shift.py <reps> <idmax_base>
"""
import sys, numpy as np, pickle, time
from sklearn.linear_model import LogisticRegression
from lib import *
import crc

FAMS = ["dispatch", "topology", "sevtau", "weak", "ops"]

def covariates(ctx):
    pm = np.stack([r["te"][5] for r in ctx.R]).astype(float)               # pre-fault electrical power of all machines
    cv = pm.std(1) / (np.abs(pm.mean(1)) + 1e-6)
    return np.stack([ctx.lam, ctx.tau, ctx.rf, np.log10(ctx.xf), ctx.preout.astype(float), cv, pm.sum(1)], 1)

def domain_weights(Zc, Zt):
    """density ratio dQ/dP at the calibration points, from a logistic domain classifier (calibration vs. target)."""
    mu, sd = Zc.mean(0), Zc.std(0) + 1e-9
    X = np.vstack([(Zc - mu) / sd, (Zt - mu) / sd]); lab = np.r_[np.zeros(len(Zc)), np.ones(len(Zt))]
    clf = LogisticRegression(C=1.0, max_iter=500).fit(X, lab)
    p = clf.predict_proba((Zc - mu) / sd)[:, 1]
    w = p / (1 - p) * len(Zc) / len(Zt)
    return np.clip(w, 0.05, 20.0)

def main(reps, idmax):
    base = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < idmax, gov=True)
    fams = {f: Ctx([f"sims_ieee39_{f}"], gov=True) for f in FAMS}
    Zb = covariates(base); Zf = {f: covariates(c) for f, c in fams.items()}
    print("base", base.n, base.y.mean().round(3), {f: (c.n, c.y.mean().round(3)) for f, c in fams.items()}, flush=True)
    results = {}; K = 100
    ms = (0, 25, 50, 100)
    for r in range(reps):
        t0 = time.time(); rs = np.random.RandomState(1000 + r)
        tr_lines, un_lines = line_partition(base, rs, 19)
        tr_idx, _ = train_split(base, rs, tr_lines)
        nets = Nets(base, tr_idx, seed=r); S = nets.S
        Mb = nets.margins(base); pool = base.idx(np.isin(base.line, un_lines))
        Mf = {f: nets.margins(c) for f, c in fams.items()}
        P = {f: c.idx(np.isin(c.line, un_lines)) for f, c in fams.items()}
        for k in range(K):
            pp = rs.permutation(pool); cal, te0 = pp[:len(pp) // 2], pp[len(pp) // 2:]
            ths, thu = crc.calibrate(Mb[cal], S, base.y[cal], 0.05, 0.05)
            results.setdefault(("base", "none"), []).append(crc.evaluate(Mb[te0], S, base.y[te0], ths, thu))
            for f in FAMS:
                c = fams[f]; Pf = P[f]
                results.setdefault((f, "none"), []).append(crc.evaluate(Mf[f][Pf], S, c.y[Pf], ths, thu))
                # weighted CRC (covariate shift, estimated density ratio)
                w = domain_weights(Zb[cal], Zf[f][Pf])
                wn = w / w[base.y[cal]].mean() if base.y[cal].any() else w
                t2, u2 = crc.calibrate(Mb[cal], S, base.y[cal], 0.05, 0.05, mode="weighted", weights=wn, w_test=1.0)
                results.setdefault((f, "weighted"), []).append(crc.evaluate(Mf[f][Pf], S, c.y[Pf], t2, u2))
                # recalibration with m labelled shifted cases added to the base calibration data
                pf = rs.permutation(Pf)
                for m in ms[1:]:
                    sh, tt = pf[:m], pf[m:]
                    Mc = np.vstack([Mb[cal], Mf[f][sh]]); yc = np.r_[base.y[cal], c.y[sh]]
                    t3, u3 = crc.calibrate(Mc, S, yc, 0.05, 0.05)
                    results.setdefault((f, f"recal{m}"), []).append(crc.evaluate(Mf[f][tt], S, c.y[tt], t3, u3))
                # calibration on shifted data only (half/half)
                h = len(pf) // 2
                t4, u4 = crc.calibrate(Mf[f][pf[:h]], S, c.y[pf[:h]], 0.05, 0.05)
                results.setdefault((f, "shift_only"), []).append(crc.evaluate(Mf[f][pf[h:]], S, c.y[pf[h:]], t4, u4))
        print("rep", r, round(time.time() - t0), {f: round(float(np.mean([e["fdr"] for e in results[(f, "none")][-K:]])), 3) for f in FAMS}, flush=True)
        pickle.dump({k: summarize(v) for k, v in results.items()}, open("shift_results.pkl", "wb"))

if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
