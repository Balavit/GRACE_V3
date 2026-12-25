"""Remedy for operating-condition shift: train AND calibrate on a mixture of operating conditions (base + 5 shift families).
Unseen lines only.  Compares with the base-only predictor of exp_shift.  usage: python exp_shift2.py <reps>
"""
import sys, numpy as np, pickle, time
from lib import *
import crc
FAMS = ["dispatch", "topology", "sevtau", "weak", "ops"]
def main(reps):
    ctx = Ctx(["sims"] + [f"sims_ieee39_{f}" for f in FAMS], flt=lambda r: (r["_src"] != "sims") or r["sc"]["id"] < 3600, gov=True)
    fam = ctx.family; y = ctx.y
    print("mixture", ctx.n, {f: int((fam == f).sum()) for f in ["base"] + FAMS}, flush=True)
    res = {}; K = 100
    def rec(k, v): res.setdefault(k, []).append(v)
    for r in range(reps):
        rs = np.random.RandomState(1000 + r); t0 = time.time()
        tr_lines, un_lines = line_partition(ctx, rs, 19); tr_idx, _ = train_split(ctx, rs, tr_lines)
        nets = Nets(ctx, tr_idx, seed=r); Mk, S = nets.margins(ctx), nets.S
        pool = ctx.idx(np.isin(ctx.line, un_lines))
        for k in range(K):
            pp = rs.permutation(pool); cal, te = pp[:len(pp) // 2], pp[len(pp) // 2:]
            for mode in ("crc", "pac"):
                ths, thu = crc.calibrate(Mk[cal], S, y[cal], 0.05, 0.05, mode=mode)
                rec(("all", mode), crc.evaluate(Mk[te], S, y[te], ths, thu))
                for f in ["base"] + FAMS:
                    m = te[fam[te] == f]; rec((f, mode), crc.evaluate(Mk[m], S, y[m], ths, thu))
            # family-conditional (Mondrian over the family label, treated as observable)
            th, thu = crc.calibrate_groups(Mk[cal], S, y[cal], fam[cal], 0.05, 0.05)
            for f in ["base"] + FAMS:
                m = te[fam[te] == f]
                if len(m): rec((f, "mond_family"), crc.evaluate(Mk[m], S, y[m], th.get(f, np.inf), thu))
        print("rep", r, round(time.time() - t0), {f: round(float(np.mean([e["fdr"] for e in res[(f, "crc")][-K:]])), 3) for f in ["base"] + FAMS}, flush=True)
        pickle.dump({k: summarize(v) for k, v in res.items()}, open("shift2_results.pkl", "wb"))
if __name__ == "__main__":
    main(int(sys.argv[1]))
