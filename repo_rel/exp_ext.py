"""Additional experiments on the IEEE 39-bus system (Protocol A, unseen lines, same partitions as exp_stats / exp_robust).

 (1) calibration-set size: GRACE with only n calibration contingencies (n = 60 ... all)
 (2) training-set size   : predictor trained on 25 % / 50 % of the training contingencies
 (3) predictor-agnostic  : the same CRC rule on top of gradient boosting, logistic regression and the MLP
usage: python exp_ext.py <reps> <splits>
"""
import sys, numpy as np, pickle, time
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from lib import *
import crc

NCAL = (60, 120, 250, 500, 0)          # 0 = all
FRACS = (0.25, 0.5)

def logit_margin(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return -np.log(p / (1 - p))          # > 0: stable

def scale_from_train(M, tr_idx):
    return np.maximum(M[tr_idx].std(0), 1e-3)

def logreg_margins(ctx, tr_idx):
    out = []
    for W in WINDOWS:
        F = lambda D: np.concatenate([D["X"][..., :3].reshape(len(D["X"]), -1), D["pm0"]], 1)
        Dtr = ctx.sub(W, tr_idx); sc = StandardScaler().fit(F(Dtr))
        clf = LogisticRegression(C=0.05, max_iter=400).fit(sc.transform(F(Dtr)), Dtr["unstable"].astype(int))
        out.append(clf.predict_proba(sc.transform(F(ctx.DS[W])))[:, 1])
    return logit_margin(np.stack(out, 1))

def main(reps, K):
    ctx = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < 3600, gov=True); y = ctx.y
    res = {}
    def rec(k, d): res.setdefault(k, []).append(d)
    for r in range(reps):
        t0 = time.time(); rs = np.random.RandomState(1000 + r)
        tr_lines, un_lines = line_partition(ctx, rs, 19); tr_idx, _ = train_split(ctx, rs, tr_lines)
        pool = ctx.idx(np.isin(ctx.line, un_lines))
        variants = {}
        nets = Nets(ctx, tr_idx, seed=r); variants["mlp"] = (nets.margins(ctx), nets.S)
        for f in FRACS:
            sub = np.random.RandomState(5 + r).permutation(tr_idx)[:int(f * len(tr_idx))]
            nf = Nets(ctx, sub, seed=r); variants[f"mlp_train{int(100 * f)}"] = (nf.margins(ctx), nf.S)
        Mgb = logit_margin(gb_probs(ctx, tr_idx)); variants["gb"] = (Mgb, scale_from_train(Mgb, tr_idx))
        Mlr = logreg_margins(ctx, tr_idx); variants["logreg"] = (Mlr, scale_from_train(Mlr, tr_idx))
        for k in range(K):
            pp = rs.permutation(pool); cal, te = pp[:len(pp) // 2], pp[len(pp) // 2:]
            for nm, (M, S) in variants.items():
                ths, thu = crc.calibrate(M[cal], S, y[cal], 0.05, 0.05)
                rec((nm, "crc"), crc.evaluate(M[te], S, y[te], ths, thu))
                if nm == "mlp":
                    for n in NCAL:
                        c = cal if n == 0 else cal[:n]
                        ths, thu = crc.calibrate(M[c], S, y[c], 0.05, 0.05)
                        e = crc.evaluate(M[te], S, y[te], ths, thu); e["n_cal_unst"] = int(y[c].sum()); e["vacuous"] = float(not np.isfinite(ths))
                        rec(("ncal", n), e)
                        ths, thu = crc.calibrate(M[c], S, y[c], 0.05, 0.05, mode="pac")
                        rec(("ncal_pac", n), crc.evaluate(M[te], S, y[te], ths, thu))
        print("rep", r, round(time.time() - t0), {nm: round(float(np.mean([e["fdr"] for e in res[(nm, "crc")][-K:]])), 3) for nm in variants},
              {nm: round(float(np.mean([e["far"] for e in res[(nm, "crc")][-K:]])), 3) for nm in variants}, flush=True)
        pickle.dump({k: summarize(v) for k, v in res.items()}, open("ext_results.pkl", "wb"))

if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
