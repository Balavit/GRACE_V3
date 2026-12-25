"""Other systems with a random contingency split (S1; fault locations seen in training): usage python exp_sys.py <name> <dir> <reps>
Complements exp_stats (unseen lines).  60 % train, 40 % pool split at random into calibration/test halves (100 draws)."""
import sys, numpy as np, pickle, time
from lib import *
import crc
def main(name, d, reps):
    ctx = Ctx(d.split(","), flt=lambda r: True, gov=True); y = ctx.y; R = {}; K = 100
    print(name, ctx.n, y.mean().round(3), flush=True)
    for r in range(reps):
        rs = np.random.RandomState(3000 + r); t0 = time.time()
        p = rs.permutation(ctx.n); tr = p[:int(.6 * ctx.n)]; pool = p[int(.6 * ctx.n):]
        Mk, S, _ = dd_margins(ctx, tr, seed=r)
        for k in range(K):
            q = rs.permutation(pool); cal, te = q[:len(q) // 2], q[len(q) // 2:]
            for a in (0.05, 0.10, 0.15):
                for mode in ("crc", "emp", "pac", "marginal"):
                    ths, thu = crc.calibrate(Mk[cal], S, y[cal], a, 0.05, mode=mode)
                    R.setdefault((mode, a), []).append(crc.evaluate(Mk[te], S, y[te], ths, thu))
        acc = [((Mk[pool, k] < 0) == y[pool]).mean() for k in range(Mk.shape[1])]
        R.setdefault("acc", []).append(acc)
        print("rep", r, round(time.time() - t0), "acc", np.round(acc, 3), "crc.05 fdr", np.mean([e["fdr"] for e in R[("crc", 0.05)][-K:]]).round(3),
              "far", np.mean([e["far"] for e in R[("crc", 0.05)][-K:]]).round(3), flush=True)
        pickle.dump({k: (summarize(v) if k != "acc" else np.array(v)) for k, v in R.items()}, open(f"sys_{name}.pkl", "wb"))
if __name__ == "__main__": main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
