"""lambda_phys sweep on the FULL data set (reviewer items M4a / R2-4).

The physics weight of the PI variant is lambda_phys = 0.01 * beta_p (see model.SwingNet.loss).  beta_p = 0.01, 0.1, 1, 10, 100
therefore spans lambda_phys = 1e-4 ... 1.  For every value and every partition the script reports the fixed-rule accuracy / FDR / FAR / margin MAE at
each decision instant, the swing residual r_B and the GRACE (CRC, alpha = 0.05) FDR, FAR and mean decision time.

usage: python exp_lambda_sweep.py <reps> <idmax> [start] [outfile]
       python exp_lambda_sweep.py 12 3600            # full 39-bus data set (sims/), 12 partitions, about 3,398 usable contingencies
Results are written after every partition, so a run can be resumed with <start>.   STATUS: run on the full data set, 12 partitions (Supplement S16, part F).
"""
import sys, time, pickle, numpy as np
from lib import *
import crc

BETAS = [0.01, 0.1, 1.0, 10.0, 100.0]

def fit_pi(ctx, tr_idx, W, seed, beta_p, iters=700):
    D = ctx.sub(W, tr_idx)
    net = SwingNet(W, H, ctx.M, ctx.Kg, hidden=96, seed=seed, C=D["X"].shape[-1], beta_f=1, beta_p=beta_p)
    net.fit(D, iters=iters, batch=128, seed=seed)
    return net

def main(reps, idmax, start=0, outf="lambda_sweep_results.pkl", iters=700, nsplit=100):
    ctx = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < idmax, gov=True)
    y = ctx.y; out = dict(betas=BETAS, lam_phys=[0.01 * b for b in BETAS], rep={}, n=ctx.n)
    for r in range(start, reps):
        rs = np.random.RandomState(1000 + r)
        tr_lines, un_lines = line_partition(ctx, rs, 19); tr_idx, _ = train_split(ctx, rs, tr_lines)
        pool = ctx.idx(np.isin(ctx.line, un_lines)); R_ = dict(pool=pool)
        for b in BETAS:
            t0 = time.time(); Mk, S, fixed, phys = [], [], [], None
            for W in WINDOWS:
                net = fit_pi(ctx, tr_idx, W, r, b, iters)
                m, traj = net.predict(ctx.DS[W]); Mk.append(m)
                Dtr = ctx.sub(W, tr_idx); S.append(max(float(np.median(np.abs(net.predict(Dtr)[0] - Dtr["tsi"]))), 1e-4))
                yh = m[pool] < 0; yy = y[pool]
                fixed.append(dict(acc=float((yh == yy).mean()), fdr=float((~yh & yy).sum() / yy.sum()), far=float((yh & ~yy).sum() / (~yy).sum()),
                                  mae=float(np.abs(m[pool] - ctx.tsi[pool]).mean())))
                if W == 10 and traj is not None:
                    rA, rB = net.residual(traj, ctx.DS[W]["pm0"]); phys = dict(rB=float(np.sqrt(np.mean(rB[pool] ** 2))), rA=float(np.sqrt(np.mean(rA[pool] ** 2))))
            Mk = np.stack(Mk, 1); S = np.array(S); ev = []
            for k in range(nsplit):
                pp = rs.permutation(pool); cal, te = pp[:len(pp) // 2], pp[len(pp) // 2:]
                ths, thu = crc.calibrate(Mk[cal], S, y[cal], 0.05, 0.05); ev.append(crc.evaluate(Mk[te], S, y[te], ths, thu))
            R_[b] = dict(fixed=fixed, phys=phys, grace=summarize(ev), time=time.time() - t0)
            print("rep", r, "lambda_phys", 0.01 * b, "acc150", round(fixed[-1]["acc"], 3), "rB", None if phys is None else round(phys["rB"], 2),
                  "| GRACE fdr", np.mean([e["fdr"] for e in ev]).round(3), "far", np.mean([e["far"] for e in ev]).round(3),
                  "t", np.mean([e["t_mean"] for e in ev]).round(1), flush=True)
        out["rep"][r] = R_; pickle.dump(out, open(outf, "wb"))

if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0, sys.argv[4] if len(sys.argv) > 4 else "lambda_sweep_results.pkl")
