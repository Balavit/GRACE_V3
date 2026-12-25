"""Asymmetric time-adaptive rule: alarms may be issued at any instant, but a 'stable' decision is only allowed from instant k0 on (hold-off).
Instants 30,60,100,150,250,400,600 ms.  usage: GRACE_WINDOWS=3,6,10,15,25,40,60 python exp_late2.py <reps> <splits>"""
import sys, os, numpy as np, pickle, time
from lib import *
import crc
from attrs import attributes
assert os.environ.get("GRACE_WINDOWS")
def crit2(Mk, S, th_u, k0):
    a = Mk / S; u = (Mk + th_u * S) < 0; K = Mk.shape[1]
    first_u = np.where(u.any(1), u.argmax(1), K); c = np.full(len(Mk), -np.inf)
    for k in range(k0, K):
        ok = k < first_u; c[ok] = np.maximum(c[ok], a[ok, k])
    return c
def decide2(Mk, S, ths, thu, k0):
    n, K = Mk.shape; dec = np.ones(n, int); step = np.full(n, K - 1); und = np.ones(n, bool)
    for k in range(K):
        o = und.copy(); st = o & (Mk[:, k] - ths * S[k] > 0) if k >= k0 else np.zeros(n, bool)
        un = o & ~st & (Mk[:, k] + thu * S[k] < 0); dec[st] = 0; dec[un] = 1; step[st | un] = k; und[st | un] = False
    return dec, step
def main(reps, KS):
    ctx = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < 3600, gov=False); y = ctx.y
    tl = np.array([attributes(r)["t_loss"] for r in ctx.R]); late = y & (tl > 1.0); mid = y & (tl > 0.6) & (tl <= 1.0); fast = y & (tl <= 0.6)
    res = {}
    for r in range(reps):
        t0 = time.time(); rs = np.random.RandomState(1000 + r)
        tr_lines, un_lines = line_partition(ctx, rs, 19); tr_idx, _ = train_split(ctx, rs, tr_lines)
        nets = Nets(ctx, tr_idx, seed=r); Mk, S = nets.margins(ctx), nets.S; pool = ctx.idx(np.isin(ctx.line, un_lines))
        for k in range(KS):
            pp = rs.permutation(pool); cal, te = pp[:len(pp) // 2], pp[len(pp) // 2:]
            st = ~y[cal]; thu = crc.thr_crc(crc.crit_alarm(Mk[cal][st], S), 0.05); thu = 1e6 if not np.isfinite(thu) else thu
            for k0 in range(0, 7):
                c = crit2(Mk[cal][y[cal]], S, thu, k0); ths = crc.thr_crc(c, 0.05)
                dec, step = decide2(Mk[te], S, ths, thu, k0); tms = np.array(WINDOWS)[step] * 10.0; yt = y[te]
                m = lambda g: ((dec == 0) & g[te]).sum() / max(g[te].sum(), 1)
                res.setdefault(k0, []).append(dict(fdr=((dec == 0) & yt).sum() / max(yt.sum(), 1), far=((dec == 1) & ~yt).sum() / max((~yt).sum(), 1), t_mean=tms.mean(),
                                                    t_stable=tms[~yt].mean(), t_unst=tms[yt].mean(), miss_late=m(late), miss_mid=m(mid), miss_fast=m(fast)))
        print("rep", r, round(time.time() - t0), {k0: (round(float(np.mean([d["fdr"] for d in res[k0][-KS:]])), 3), round(float(np.mean([d["miss_late"] for d in res[k0][-KS:]])), 3), round(float(np.mean([d["far"] for d in res[k0][-KS:]])), 3)) for k0 in res}, flush=True)
        pickle.dump({k: summarize(v) for k, v in res.items()}, open("late2_results.pkl", "wb"))
if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]))
