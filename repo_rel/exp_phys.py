"""Does physics help?  (Reviewer comment 7)  Loss-based variants (PI, warm-start, PCGrad, structured head) and
feature-based use of the governor-aware swing equation (acceleration estimate with / without the governor term).
usage: python exp_phys.py <reps> <idmax>
"""
import sys, numpy as np, pickle, time
from lib import *
import crc

def fit_variant(kind, ctx, tr_idx, W, seed, iters=700):
    D = ctx.sub(W, tr_idx); C = D["X"].shape[-1]
    kw = dict(hidden=96, seed=seed, C=C)
    if kind in ("DD", "DD+acc0", "DD+accG"): net = SwingNet(W, H, ctx.M, ctx.Kg, beta_f=0, beta_p=0, **kw); f = {}
    elif kind == "MT": net = SwingNet(W, H, ctx.M, ctx.Kg, beta_f=1, beta_p=0, **kw); f = {}
    elif kind == "PI": net = SwingNet(W, H, ctx.M, ctx.Kg, beta_f=1, beta_p=1, **kw); f = {}
    elif kind == "PI-warm":
        net = SwingNet(W, H, ctx.M, ctx.Kg, beta_f=1, beta_p=1, **kw); f = dict(bp_sched=lambda i: 0.0 if i <= iters // 2 else 1.0)
    elif kind == "PI-pcgrad": net = SwingNet(W, H, ctx.M, ctx.Kg, beta_f=1, beta_p=1, **kw); f = dict(pcgrad=True)
    elif kind == "PI-hard": net = SwingNet(W, H, ctx.M, ctx.Kg, beta_f=1, beta_p=0, hard=True, **kw); f = {}
    elif kind == "PI-long": net = SwingNet(W, H, ctx.M, ctx.Kg, beta_f=1, beta_p=1, **kw); f = {}; iters = 3 * iters
    net.fit(D, iters=iters, batch=128, seed=seed, **f)
    return net

def main(reps, idmax, start=0, outf='phys_results.pkl'):
    flt = lambda r: r["sc"]["id"] < idmax
    ctx = Ctx(["sims"], flt=flt, gov=True)
    ctx0 = Ctx(["sims"], flt=flt, gov=True, extra="acc_const")
    ctxG = Ctx(["sims"], flt=flt, gov=True, extra="acc_gov")
    assert (ctx.ID == ctx0.ID).all() and (ctx.ID == ctxG.ID).all()
    kinds = ["DD", "MT", "PI", "PI-warm", "PI-pcgrad", "PI-hard", "PI-long", "DD+acc0", "DD+accG"]
    out = dict(kinds=kinds, rep={}); y = ctx.y
    for r in range(start, reps):
        rs = np.random.RandomState(1000 + r)
        tr_lines, un_lines = line_partition(ctx, rs, 19); tr_idx, _ = train_split(ctx, rs, tr_lines)
        pool = ctx.idx(np.isin(ctx.line, un_lines)); R_ = dict(pool=pool)
        for kind in kinds:
            cx = ctx0 if kind == "DD+acc0" else ctxG if kind == "DD+accG" else ctx
            Mk, S, fixed, phys = [], [], [], None; t0 = time.time()
            for W in WINDOWS:
                net = fit_variant(kind, cx, tr_idx, W, seed=r)
                m, traj = net.predict(cx.DS[W]); Mk.append(m)
                Dtr = cx.sub(W, tr_idx); S.append(max(float(np.median(np.abs(net.predict(Dtr)[0] - Dtr["tsi"]))), 1e-4))
                yh = m[pool] < 0; yy = y[pool]
                fixed.append(dict(acc=float((yh == yy).mean()), fdr=float((~yh & yy).sum() / yy.sum()), far=float((yh & ~yy).sum() / (~yy).sum()),
                                  mae=float(np.abs(m[pool] - ctx.tsi[pool]).mean())))
                if W == 10 and traj is not None and r == 0:
                    sel_ = np.r_[pool[y[pool]][:30], pool[~y[pool]][:30]]
                    out.setdefault("traj", {})[kind] = dict(idx=sel_, traj=traj[sel_].astype(np.float32), m=m[sel_])
                    out["traj_true"] = dict(idx=sel_, Y=cx.DS[W]["Y"][sel_], X=cx.DS[W]["X"][sel_][..., :3], tsi=ctx.tsi[sel_])
                if W == 10 and traj is not None:
                    rA, rB = net.residual(traj, cx.DS[W]["pm0"])
                    phys = dict(rB=float(np.sqrt(np.mean(rB[pool] ** 2))), rA=float(np.sqrt(np.mean(rA[pool] ** 2))),
                                traj_mse=float(np.mean(((traj[pool, 1:] - cx.DS[W]["Y"][pool, 1:]) / net.ysd) ** 2)))
            Mk = np.stack(Mk, 1); S = np.array(S)
            ev = []
            for k in range(100):
                pp = rs.permutation(pool); cal, te = pp[:len(pp) // 2], pp[len(pp) // 2:]
                ths, thu = crc.calibrate(Mk[cal], S, y[cal], 0.05, 0.05); ev.append(crc.evaluate(Mk[te], S, y[te], ths, thu))
            R_[kind] = dict(fixed=fixed, phys=phys, grace=summarize(ev), time=time.time() - t0)
            print("rep", r, kind, "acc150", round(fixed[-1]["acc"], 3), "fdr150", round(fixed[-1]["fdr"], 3), "| GRACE fdr", np.mean([e["fdr"] for e in ev]).round(3),
                  "far", np.mean([e["far"] for e in ev]).round(3), "t", np.mean([e["t_mean"] for e in ev]).round(1), flush=True)
        out["rep"][r] = R_
        pickle.dump(out, open(outf, "wb"))

if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv)>3 else 0, sys.argv[4] if len(sys.argv)>4 else 'phys_results.pkl')
