"""Robustness to measurement degradation, and the swing-residual as a data-quality gate (Reviewer comments 6 and 7).
usage: python exp_robust.py <reps> <idmax>
"""
import sys, numpy as np, pickle, time
from sklearn.metrics import roc_auc_score
from lib import *
import crc
from data import DT

SPECS = [("noise", 1.0), ("noise", 3.0), ("dropout", 0.05), ("dropout", 0.2), ("pmu_loss", 0.1), ("pmu_loss", 0.3), ("skew", 2), ("skew", 4)]

def resid_score(X, M, K):
    """RMS of the swing residual r^omega (eq. 5) over a measured window X (N,W,ng,3); one scalar per case."""
    w = X[..., 1] / 100.0; dp = X[..., 2]
    r = M * (w[:, 1:] - w[:, :-1]) / DT + 0.5 * (dp[:, 1:] + dp[:, :-1]) + K * 0.5 * (w[:, 1:] + w[:, :-1])
    return np.sqrt((r ** 2).mean((1, 2)))

def gated_eval(Mk, S, y, ths, thu, flag):
    """flag (n,K): data-quality alarm at instant k. A case still undecided when it is flagged is declared unstable (alarm) at once."""
    dec, step, und = crc.decide(Mk, S, ths, thu)
    kf = np.where(flag.any(1), flag.argmax(1), Mk.shape[1])
    over = (kf < Mk.shape[1]) & ((step > kf) | und)
    dec = np.where(over, 1, dec); step = np.where(over, kf, step)
    t = np.array(WINDOWS)[step] * 10.0
    return dict(fdr=((dec == 0) & y).sum() / max(y.sum(), 1), far=((dec == 1) & ~y).sum() / max((~y).sum(), 1), t_mean=t.mean(), flagged=float(over.mean()))

def main(reps, idmax, start=0, outf='robust_results.pkl'):
    ctx = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < idmax, gov=True)
    Kfull = ctx.R[0]["Sn"] / (0.05 * 100.0); Kz = np.zeros(ctx.ng)
    recs = ctx.R; out = {}; y = ctx.y
    for r in range(start, reps):
        rs = np.random.RandomState(1000 + r)
        tr_lines, un_lines = line_partition(ctx, rs, 19); tr_idx, _ = train_split(ctx, rs, tr_lines)
        nets = Nets(ctx, tr_idx, seed=r); S = nets.S; Mc = nets.margins(ctx)
        pool = ctx.idx(np.isin(ctx.line, un_lines)); pp = rs.permutation(pool); cal, te = pp[:len(pp) // 2], pp[len(pp) // 2:]
        ths, thu = crc.calibrate(Mc[cal], S, y[cal], 0.05, 0.05)
        scores_clean = {nm: np.stack([resid_score(ctx.DS[W]["X"][..., :3], ctx.M, K) for W in WINDOWS], 1) for nm, K in (("const", Kz), ("droop", Kfull), ("gov", ctx.Kg))}
        gate_th = {nm: np.quantile(s[cal], 0.99, axis=0) for nm, s in scores_clean.items()}      # per-instant 99th pct of clean calibration cases
        R_ = dict(clean=crc.evaluate(Mc[te], S, y[te], ths, thu))
        for spec in SPECS:
            rng = np.random.RandomState(77 + r)
            DSx = {W: build(recs, W, corrupt_spec=spec, rng=rng) for W in WINDOWS}
            # make sure the order matches ctx.ID
            for W in WINDOWS: assert (DSx[W]["id"] == ctx.ID).all()
            Mx = nets.margins(ctx, DSx)
            ent = dict(mismatch=crc.evaluate(Mx[te], S, y[te], ths, thu))
            t2, u2 = crc.calibrate(Mx[cal], S, y[cal], 0.05, 0.05); ent["matched"] = crc.evaluate(Mx[te], S, y[te], t2, u2)
            sx = {nm: np.stack([resid_score(DSx[W]["X"][..., :3], ctx.M, K) for W in WINDOWS], 1) for nm, K in (("const", Kz), ("droop", Kfull), ("gov", ctx.Kg))}
            for nm in sx:
                ent["gate_" + nm] = gated_eval(Mx[te], S, y[te], ths, thu, sx[nm][te] > gate_th[nm])
                ent["gate_clean_" + nm] = gated_eval(Mc[te], S, y[te], ths, thu, scores_clean[nm][te] > gate_th[nm])
                # detection quality: AUROC between clean and corrupted windows (all unseen cases), per instant and best instant
                auc = [roc_auc_score(np.r_[np.zeros(len(te)), np.ones(len(te))], np.r_[scores_clean[nm][te, k], sx[nm][te, k]]) for k in range(len(WINDOWS))]
                ent["auc_" + nm] = auc
            R_[spec] = ent
            print("rep", r, spec, "mismatch FDR", round(ent["mismatch"]["fdr"], 3), "matched", round(ent["matched"]["fdr"], 3), "gate_gov", round(ent["gate_gov"]["fdr"], 3),
                  "far", round(ent["gate_gov"]["far"], 3), "auc150", {nm: round(ent["auc_" + nm][-1], 2) for nm in ("const", "droop", "gov")}, flush=True)
        out[r] = R_; pickle.dump(out, open(outf, "wb"))

if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv)>3 else 0, sys.argv[4] if len(sys.argv)>4 else 'robust_results.pkl')
