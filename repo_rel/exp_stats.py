"""Repeated full-pipeline experiments: random line partitions -> retrain -> calibrate -> test, under two exchangeability protocols.

Protocol A (contingency-exchangeable, the setting of Theorem 1): the *unseen population* is the set of contingencies on lines never
         used to train the predictor; calibration/test = random split of that pool.
Protocol B (line-disjoint stress test): the unseen lines are split into calibration lines and test lines.
usage: python exp_stats.py <name> <dirs comma sep> <n_train_lines> <reps> <baseline_reps> [gov] [filter_max_id]
"""
import sys, numpy as np, pickle, time
from lib import *
import crc

ALPHAS = (0.05, 0.10, 0.15, 0.20)

def rec(store, key, d): store.setdefault(key, []).append(d)

def run_rep(ctx, r, n_tr, KA, KB, baselines, beta=0.05, n_ens=5):
    rs = np.random.RandomState(1000 + r)
    tr_lines, un_lines = line_partition(ctx, rs, n_tr)
    tr_idx, naive_idx = train_split(ctx, rs, tr_lines)
    pool = ctx.idx(np.isin(ctx.line, un_lines)); y = ctx.y
    Mk, S, ttr = dd_margins(ctx, tr_idx, seed=r)
    out = dict(rep=r, tr_lines=list(tr_lines), un_lines=list(un_lines), Mk=Mk.astype(np.float32), S=S, ttrain=ttr,
               pool=pool, naive=naive_idx, train=tr_idx, res={})
    res = out["res"]
    extra = {}
    if baselines:
        t0 = time.time()
        extra["p"] = gb_probs(ctx, tr_idx); extra["pu"] = gb_probs(ctx, tr_idx, {0: 1, 1: 5}); extra["ps"] = gb_probs(ctx, tr_idx, {0: 5, 1: 1})
        extra["rho"] = {rho: (gb_probs(ctx, tr_idx, {0: 1, 1: rho}, iters=150), gb_probs(ctx, tr_idx, {0: rho, 1: 1}, iters=150)) for rho in (10, 30)}
        extra["rho"][5] = (extra["pu"], extra["ps"])
        ens = [Mk] + [dd_margins(ctx, tr_idx, seed=100 * r + s)[0] for s in range(1, n_ens)]
        E = np.stack(ens, 0); extra["Mbar"] = E.mean(0); extra["sig"] = E.std(0)
        extra["Sens"] = extra["sig"] + 0.1 * np.median(S)
        out["t_baselines"] = time.time() - t0
    Mlast, Slast = Mk[:, -1:], S[-1:]
    dism = np.zeros(ctx.n); ntest = np.zeros(ctx.n); tsum = np.zeros(ctx.n)
    # ------------------------------------------------------------------ protocol A
    for k in range(KA):
        cal, te = (lambda p: (p[:len(p) // 2], p[len(p) // 2:]))(rs.permutation(pool))
        for a in ALPHAS:
            ths, thu = crc.calibrate(Mk[cal], S, y[cal], a, beta)
            e = crc.evaluate(Mk[te], S, y[te], ths, thu); rec(res, ("A", "crc", a), e)
            if a == 0.05:
                dec, step, _ = crc.decide(Mk[te], S, ths, thu)
                dism[te] += ((dec == 0) & y[te]); ntest[te] += 1; tsum[te] += np.array(WINDOWS)[step] * 10.0
            for mode in ("emp", "marginal", "pac"):
                ths, thu = crc.calibrate(Mk[cal], S, y[cal], a, beta, mode=mode)
                rec(res, ("A", mode, a), crc.evaluate(Mk[te], S, y[te], ths, thu))
            ths, thu = crc.calibrate(Mlast[cal], Slast, y[cal], a, beta)
            e = crc.evaluate(Mlast[te], Slast, y[te], ths, thu); e["t_mean"] = 150.0; rec(res, ("A", "fixed150", a), e)
        if baselines:
            tec = np.zeros(ctx.n, bool); tec[te] = True
            rec(res, ("A", "ta_cons", 0.05), ta_consistency(extra["pu"][te], extra["ps"][te], extra["p"][te], y[te]))
            for a in ALPHAS:
                rec(res, ("A", "ta_cons_tuned", a), tuned_cons(extra, cal, te, y, a))
                for mode, nm in (("crc", "grace_ens"), ("emp", "ta_ens_emp")):
                    ths, thu = crc.calibrate(extra["Mbar"][cal], extra["Sens"][cal], y[cal], a, beta, mode=mode)
                    rec(res, ("A", nm, a), crc.evaluate(extra["Mbar"][te], extra["Sens"][te], y[te], ths, thu))
    out["case_dism"] = (dism, ntest, tsum)
    # ------------------------------------------------------------------ protocol B
    nl = len(un_lines) // 2
    for k in range(KB):
        cl = rs.choice(un_lines, nl, replace=False)
        cal = pool[np.isin(ctx.line[pool], cl)]; te = pool[~np.isin(ctx.line[pool], cl)]
        for a in ALPHAS:
            ths, thu = crc.calibrate(Mk[cal], S, y[cal], a, beta); rec(res, ("B", "crc", a), crc.evaluate(Mk[te], S, y[te], ths, thu))
            ths, thu = crc.calibrate(Mk[naive_idx], S, y[naive_idx], a, beta); rec(res, ("B", "naive", a), crc.evaluate(Mk[te], S, y[te], ths, thu))
            ths, thu = crc.calibrate(Mk[cal], S, y[cal], a, beta, mode="cluster", groups=ctx.line[cal])
            rec(res, ("B", "cluster", a), crc.evaluate(Mk[te], S, y[te], ths, thu))
            ths, thu = crc.calibrate(Mk[cal], S, y[cal], a, beta, mode="pac"); rec(res, ("B", "pac", a), crc.evaluate(Mk[te], S, y[te], ths, thu))
        if baselines:
            rec(res, ("B", "ta_cons", 0.05), ta_consistency(extra["pu"][te], extra["ps"][te], extra["p"][te], y[te]))
            for a in (0.05,):
                rec(res, ("B", "ta_cons_tuned", a), tuned_cons(extra, cal, te, y, a))
                for mode, nm in (("crc", "grace_ens"), ("emp", "ta_ens_emp")):
                    ths, thu = crc.calibrate(extra["Mbar"][cal], extra["Sens"][cal], y[cal], a, beta, mode=mode)
                    rec(res, ("B", nm, a), crc.evaluate(extra["Mbar"][te], extra["Sens"][te], y[te], ths, thu))
    if baselines: out["extra"] = {k: v for k, v in extra.items() if k in ("Mbar", "sig")}
    out["res"] = {k: crc_sum(v) for k, v in res.items()}
    return out

def tuned_cons(extra, cal, te, y, alpha):
    """TA-Cons whose class-weight ratio rho is tuned on the calibration set (lowest FAR with empirical FDR <= alpha)."""
    best = None
    for rho, (pu, ps) in sorted(extra["rho"].items()):
        e = ta_consistency(pu[cal], ps[cal], extra["p"][cal], y[cal])
        if e["fdr"] <= alpha and (best is None or e["far"] < best[0]): best = (e["far"], rho)
    rho = best[1] if best else max(extra["rho"])
    pu, ps = extra["rho"][rho]
    d = ta_consistency(pu[te], ps[te], extra["p"][te], y[te]); d["rho"] = rho; return d

def crc_sum(v): return summarize(v)

if __name__ == "__main__":
    name, dirs, n_tr, reps, brep = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    gov = len(sys.argv) > 6 and sys.argv[6] == "gov"
    idmax = int(sys.argv[7]) if len(sys.argv) > 7 else None
    flt = (lambda r: r["sc"]["id"] < idmax) if idmax else None
    ctx = Ctx(dirs, flt=flt, gov=gov)
    print(name, "n", ctx.n, "unstable", ctx.y.mean().round(3), "lines", len(ctx.lines), "ng", ctx.ng, flush=True)
    KA, KB = 100, 100
    outs = []
    for r in range(reps):
        t0 = time.time()
        outs.append(run_rep(ctx, r, n_tr, KA, KB, r < brep))
        o = outs[-1]; e = o["res"][("A", "crc", 0.05)]
        print(name, "rep", r, "time", round(time.time() - t0), "A fdr", e["fdr"].mean().round(4), "B fdr", o["res"][("B", "crc", 0.05)]["fdr"].mean().round(4), flush=True)
        pickle.dump(dict(name=name, ctx_meta=dict(n=ctx.n, ID=ctx.ID, y=ctx.y, line=ctx.line, lam=ctx.lam, tau=ctx.tau, tsi=ctx.tsi), outs=outs), open(f"stats_{name}.pkl", "wb"))
