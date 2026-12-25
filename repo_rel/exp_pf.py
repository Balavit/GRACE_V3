"""External validation on the independent PowerFactory data set.  usage: python exp_pf.py <reps> <baseline_reps>"""
import sys, time, pickle, numpy as np
from pf_adapter import PFCtx
import exp_stats
def main(reps, brep):
    ctx = PFCtx(); print("PF n", ctx.n, "unstable", ctx.y.mean().round(3), "lines", len(ctx.lines), flush=True)
    outs = []
    for r in range(reps):
        t0 = time.time(); outs.append(exp_stats.run_rep(ctx, r, 20, 100, 100, r < brep)); o = outs[-1]
        print("PF rep", r, round(time.time() - t0), "A fdr", o["res"][("A", "crc", 0.05)]["fdr"].mean().round(4), "far", o["res"][("A", "crc", 0.05)]["far"].mean().round(4),
              "B fdr", o["res"][("B", "crc", 0.05)]["fdr"].mean().round(4), flush=True)
        pickle.dump(dict(name="pf", ctx_meta=dict(n=ctx.n, y=ctx.y, line=ctx.line, tau=ctx.tau, lam=ctx.lam), outs=outs), open("stats_pf.pkl", "wb"))
if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]))
