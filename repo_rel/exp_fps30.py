"""30 frames/s reporting (reviewer item R1-D4).  The ANDES records are stored at 100 Hz; a 30 frames/s PMU stream is emulated by taking every 3rd sample (33.3 ms) starting at the
clearing sample.  Decision instants are 1, 2, 3, 4 frames after clearing (33, 67, 100, 133 ms nominal).  Networks are the data-driven margin networks of exp_stats.py
(no physics term, so the 100 Hz time step does not enter); calibration is Protocol A line-disjoint-free CRC at alpha = 0.05 on the same RandomState(1000+rep) partitions.
usage: python exp_fps30.py <reps> <splits> [outfile]"""
import os, sys
os.environ["GRACE_WINDOWS"] = "1,2,3,4"
import numpy as np, pickle, time
import data
STRIDE = 3
_orig = data.build
def build_stride(recs, W, **kw):
    out = []
    for r in recs:
        r2 = dict(r); i0 = int(np.ceil(r["tc"] / data.DT - 1e-6)); n = len(r["t"])
        if i0 + (W - 1) * STRIDE >= n or i0 + (W - 1) * STRIDE + 1 > n: continue
        out.append(r)
    return _build(recs, W)
def _build(recs, W, noise=None, rng=None, corrupt_spec=None, extra=None, gov=True):
    # frame-subsampled windows: reuse data.build on records whose time axis is decimated from the clearing sample, pre-fault power taken from the original record
    recs2 = []
    for r in recs:
        i0 = int(np.ceil(r["tc"] / data.DT - 1e-6)); n = len(r["t"])
        s0 = i0 % STRIDE; idx = np.arange(s0, n, STRIDE)          # clearing sample is on the decimated grid
        r2 = dict(r); 
        for k in ("delta", "omega", "te", "t"): r2[k] = np.asarray(r[k])[idx]
        pm0 = np.asarray(r["te"])[int(round(0.05 / data.DT))]
        r2["_pm0"] = pm0; recs2.append(r2)
    return _build_core(recs2, W)
def _build_core(recs, W):
    Xs, P, T, Y, Mk, meta = [], [], [], [], [], []
    for r in recs:
        M = r["M"]; Mt = M.sum(); d = r["delta"].astype(float); w = r["omega"].astype(float) - 1.0; te = r["te"].astype(float)
        dc = d - (d * M).sum(1, keepdims=True) / Mt
        j = np.where(np.asarray(r["t"]) >= r["tc"] - 1e-6)[0]
        if len(j) == 0: continue
        i0 = int(j[0]); n = len(r["t"])
        if i0 + W > n: continue
        x = np.stack([dc, 100 * w, te - r["_pm0"]], -1); win = x[i0:i0 + W].copy()
        y = np.zeros((data.H + 1, len(M), 3)); m = np.zeros(data.H + 1); seg = x[i0 + W - 1:i0 + W + data.H]; y[:len(seg)] = seg; m[:len(seg)] = 1
        Xs.append(win); P.append(r["_pm0"]); T.append(r["tsi"]); Y.append(y); Mk.append(m); sc = r["sc"]
        meta.append((sc["id"], sc["line"], sc["lam"], sc["tau"], r["unstable"], sc["fbus"]))
    meta = np.array(meta, dtype=object)
    return dict(X=np.array(Xs), pm0=np.array(P), tsi=np.array(T), Y=np.array(Y), mask=np.array(Mk), id=meta[:, 0].astype(int), line=meta[:, 1].astype(str),
                lam=meta[:, 2].astype(float), tau=meta[:, 3].astype(float), unstable=meta[:, 4].astype(bool), fbus=meta[:, 5].astype(int))
data.build = _build
import lib
lib.build = _build
from lib import *
import crc

def main(reps, nsplit, outf="fps30_results.pkl"):
    ctx = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < 3600, gov=True); y = ctx.y; out = {}
    print("n usable", ctx.n, "windows", WINDOWS, "X shape", ctx.DS[WINDOWS[-1]]["X"].shape, flush=True)
    for r in range(reps):
        t0 = time.time(); rs = np.random.RandomState(1000 + r)
        tr_lines, un_lines = line_partition(ctx, rs, 19); tr_idx, _ = train_split(ctx, rs, tr_lines)
        pool = ctx.idx(np.isin(ctx.line, un_lines)); Mk, S, _ = dd_margins(ctx, tr_idx, seed=r)
        acc = [float(((Mk[pool, k] < 0) == y[pool]).mean()) for k in range(len(WINDOWS))]
        ev = []
        for k in range(nsplit):
            pp = rs.permutation(pool); cal, te = pp[:len(pp) // 2], pp[len(pp) // 2:]
            ths, thu = crc.calibrate(Mk[cal], S, y[cal], 0.05, 0.05); dec, step, und = crc.decide(Mk[te], S, ths, thu)
            t = (np.array(WINDOWS)[step]) * (1000.0 / 30.0)
            ev.append(dict(fdr=((dec == 0) & y[te]).sum() / y[te].sum(), far=((dec == 1) & ~y[te]).sum() / (~y[te]).sum(), t_mean=t.mean(), und=float(und.mean())))
        out[r] = dict(acc=acc, ev=ev); pickle.dump(out, open(outf, "wb"))
        print("rep", r, round(time.time() - t0), "acc", np.round(acc, 3), "FDR %.4f FAR %.4f t %.1f ms" % tuple(np.mean([[e[k] for k in ("fdr", "far", "t_mean")] for e in ev], 0)), flush=True)
if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:4])
