"""Late instabilities: extend the time-adaptive rule beyond 150 ms.  Decision instants 30,60,100,150,250,400,600 ms; the rule is evaluated on every prefix
of the instant list (the networks are independent per instant, so a prefix is exactly the rule with fewer instants).
usage: GRACE_WINDOWS=3,6,10,15,25,40,60 python exp_late.py <reps> <splits>"""
import sys, os, numpy as np, pickle, time
from lib import *
import crc
from attrs import attributes
assert os.environ.get("GRACE_WINDOWS"), "set GRACE_WINDOWS"
def main(reps, K):
    ctx = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < 3600, gov=False); y = ctx.y
    tl = np.array([attributes(r)["t_loss"] for r in ctx.R]); late = y & (tl > 1.0); fast = y & (tl <= 0.6)
    groups = dict(all=np.ones(ctx.n, bool), unst=y, late=late, mid=y & (tl > 0.6) & (tl <= 1.0), fast=fast, short_tau=y & (ctx.tau < 0.146), stable_marg=~y)
    res = {}; ends = (4, 5, 6, 7)
    for r in range(reps):
        t0 = time.time(); rs = np.random.RandomState(1000 + r)
        tr_lines, un_lines = line_partition(ctx, rs, 19); tr_idx, _ = train_split(ctx, rs, tr_lines)
        nets = Nets(ctx, tr_idx, seed=r); Mk, S = nets.margins(ctx), nets.S
        pool = ctx.idx(np.isin(ctx.line, un_lines))
        for k in range(K):
            pp = rs.permutation(pool); cal, te = pp[:len(pp) // 2], pp[len(pp) // 2:]
            for e in ends:
                ths, thu = crc.calibrate(Mk[cal][:, :e], S[:e], y[cal], 0.05, 0.05)
                dec, step, und = crc.decide(Mk[te][:, :e], S[:e], ths, thu)
                tms = np.array(WINDOWS[:e])[step] * 10.0
                d = dict(fdr=((dec == 0) & y[te]).sum() / max(y[te].sum(), 1), far=((dec == 1) & ~y[te]).sum() / max((~y[te]).sum(), 1), t_mean=tms.mean())
                for g, m in groups.items():
                    mm = m[te]
                    if g == "stable_marg": d["far_marg"] = ((dec == 1) & mm).sum() / max(mm.sum(), 1)
                    else: d["miss_" + g] = ((dec == 0) & mm).sum() / max(mm.sum(), 1) if g != "all" else d["fdr"]
                res.setdefault(e, []).append(d)
        print("rep", r, round(time.time() - t0), {e: (round(float(np.mean([d["fdr"] for d in res[e][-K:]])), 3), round(float(np.mean([d["far"] for d in res[e][-K:]])), 3), round(float(np.mean([d["miss_late"] for d in res[e][-K:]])), 3)) for e in ends}, flush=True)
        pickle.dump({e: summarize(v) for e, v in res.items()}, open("late_results.pkl", "wb"))
if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]))
