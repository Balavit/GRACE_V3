"""Direct test of the 'acceleration determines the margin' hypothesis (reviewer items M4b / R2-4).

Logistic regression on (a) the swing-equation acceleration estimate a_i = -(dPe_i + K_i dw_i)/M_i alone, (b) the raw channels (angle, speed, power),
at every decision instant, on the same line-disjoint partitions as the other experiments.  Reports accuracy and AUROC on the unseen lines.
usage: python exp_accel_test.py <reps> <idmax> [outfile]      e.g.  python exp_accel_test.py 20 3600
STATUS: run on the full data set, 20 partitions (Supplement S10).
"""
import sys, pickle, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from lib import *

def feats(D, kind):
    X = D["X"]
    if kind == "accel": F = X[..., 3].reshape(len(X), -1)                  # channel 4 = acceleration estimate (extra='acc_gov')
    else: F = np.concatenate([X[..., :3].reshape(len(X), -1), D["pm0"]], 1)
    return F

def main(reps, idmax, outf="accel_test_results.pkl"):
    ctx = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < idmax, gov=True, extra="acc_gov")
    y = ctx.y; out = dict(rep={}, windows=list(WINDOWS))
    for r in range(reps):
        rs = np.random.RandomState(1000 + r)
        tr_lines, un_lines = line_partition(ctx, rs, 19); tr_idx, _ = train_split(ctx, rs, tr_lines)
        pool = ctx.idx(np.isin(ctx.line, un_lines)); R_ = {}
        for kind in ("accel", "raw"):
            res = []
            for W in WINDOWS:
                Dtr, Dte = ctx.sub(W, tr_idx), ctx.sub(W, pool)
                sc = StandardScaler().fit(feats(Dtr, kind))
                clf = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(feats(Dtr, kind)), Dtr["unstable"].astype(int))
                p = clf.predict_proba(sc.transform(feats(Dte, kind)))[:, 1]
                res.append(dict(acc=float(((p > .5) == Dte["unstable"]).mean()), auroc=float(roc_auc_score(Dte["unstable"], p))))
            R_[kind] = res
        out["rep"][r] = R_
        print("rep", r, {k: [round(d["acc"], 3) for d in v] for k, v in R_.items()}, flush=True)
        pickle.dump(out, open(outf, "wb"))

if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "accel_test_results.pkl")
