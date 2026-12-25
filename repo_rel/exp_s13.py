"""Random split (S1: optimistic benchmark) and loading extrapolation (S3) on the extended IEEE 39-bus data.
usage: python exp_s13.py <reps> <idmax>
"""
import sys, numpy as np, pickle, time
from lib import *
import crc
from exp_shift import domain_weights

def main(reps, idmax):
    ctx = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < idmax, gov=True); y = ctx.y; lam = ctx.lam
    R = dict(S1={}, S3={}, S3bins={})
    def rec(d, k, v): d.setdefault(k, []).append(v)
    for r in range(reps):
        rs = np.random.RandomState(2000 + r); t0 = time.time()
        # ---------------- S1: random 60/40 split, calibration/test random halves of the remaining 40 %
        p = rs.permutation(ctx.n); tr = p[:int(.6 * ctx.n)]; pool = p[int(.6 * ctx.n):]
        Mk, S, _ = dd_margins(ctx, tr, seed=r)
        for k in range(100):
            q = rs.permutation(pool); cal, te = q[:len(q) // 2], q[len(q) // 2:]
            for mode in ("crc", "emp", "pac"):
                ths, thu = crc.calibrate(Mk[cal], S, y[cal], 0.05, 0.05, mode=mode); rec(R["S1"], mode, crc.evaluate(Mk[te], S, y[te], ths, thu))
        # ---------------- S3: train lam <= 1.04, calibrate 1.04 < lam <= 1.10, test lam > 1.10
        low = ctx.idx(lam <= 1.04); low = rs.permutation(low); tr3, naive = low[:int(.85 * len(low))], low[int(.85 * len(low)):]
        band = ctx.idx((lam > 1.04) & (lam <= 1.10)); test = ctx.idx(lam > 1.10)
        Mk, S, _ = dd_margins(ctx, tr3, seed=r)
        Z = lam[:, None]
        for k in range(100):
            cal = rs.choice(band, int(.8 * len(band)), replace=False); te = rs.choice(test, int(.8 * len(test)), replace=False)
            ths, thu = crc.calibrate(Mk[cal], S, y[cal], 0.05, 0.05); rec(R["S3"], "shift_crc", crc.evaluate(Mk[te], S, y[te], ths, thu))
            ths, thu = crc.calibrate(Mk[cal], S, y[cal], 0.05, 0.05, mode="pac"); rec(R["S3"], "shift_pac", crc.evaluate(Mk[te], S, y[te], ths, thu))
            nv = rs.choice(naive, int(.8 * len(naive)), replace=False)
            ths_n, thu_n = crc.calibrate(Mk[nv], S, y[nv], 0.05, 0.05); rec(R["S3"], "naive", crc.evaluate(Mk[te], S, y[te], ths_n, thu_n))
            w = domain_weights(Z[nv], Z[te]); wn = w / max(w[y[nv]].mean(), 1e-9) if y[nv].any() else w
            tw, uw = crc.calibrate(Mk[nv], S, y[nv], 0.05, 0.05, mode="weighted", weights=wn, w_test=1.0); rec(R["S3"], "weighted_naive", crc.evaluate(Mk[te], S, y[te], tw, uw))
            # FDR by extrapolation distance with the shift-aware threshold
            for lo, hi in ((1.10, 1.14), (1.14, 1.17), (1.17, 1.21)):
                tb = te[(lam[te] > lo) & (lam[te] <= hi)]
                e = crc.evaluate(Mk[tb], S, y[tb], ths, thu); rec(R["S3bins"], (lo, hi), e)
        print("rep", r, round(time.time() - t0), "S1 crc fdr", np.mean([e["fdr"] for e in R["S1"]["crc"][-100:]]).round(3),
              "S3 shift fdr", np.mean([e["fdr"] for e in R["S3"]["shift_crc"][-100:]]).round(3), "naive fdr", np.mean([e["fdr"] for e in R["S3"]["naive"][-100:]]).round(3), flush=True)
        pickle.dump({s: {k: summarize(v) for k, v in d.items()} for s, d in R.items()}, open("s13_results.pkl", "wb"))

if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
