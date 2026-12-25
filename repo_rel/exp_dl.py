"""Modern deep-learning assessors under the same calibration, on the same partitions and splits as the MLP of the paper (Protocol A, unseen lines).
usage: python exp_dl.py <reps> <splits> [archs comma-separated]"""
import sys, time, pickle, numpy as np
from lib import *
import crc
import dl_models as dm
def main(reps, K, archs):
    ctx = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < 3600, gov=True); y = ctx.y; res = {}; info = {}
    def rec(k, d): res.setdefault(k, []).append(d)
    for r in range(reps):
        t0 = time.time(); rs = np.random.RandomState(1000 + r)
        tr_lines, un_lines = line_partition(ctx, rs, 19); tr_idx, _ = train_split(ctx, rs, tr_lines); pool = ctx.idx(np.isin(ctx.line, un_lines))
        M = {}
        for arch in archs:
            t1 = time.time(); cols = []
            for W in WINDOWS:
                D = ctx.DS[W]; z, npar = dm.fit_predict(arch, D["X"][tr_idx][..., :3], D["pm0"][tr_idx], y[tr_idx].astype(np.float32), D["X"][..., :3], D["pm0"], seed=100 * r + W)
                cols.append(-z)                                  # margin: > 0 stable
            Mk = np.stack(cols, 1); S = np.maximum(Mk[tr_idx].std(0), 1e-3); M[arch] = (Mk, S); info[arch] = dict(params=npar, train_s=time.time() - t1)
        for k in range(K):
            pp = rs.permutation(pool); cal, te = pp[:len(pp) // 2], pp[len(pp) // 2:]
            for arch, (Mk, S) in M.items():
                for a in (0.05, 0.10):
                    for mode in ("crc", "emp", "pac"):
                        ths, thu = crc.calibrate(Mk[cal], S, y[cal], a, 0.05, mode=mode); rec((arch, mode, a), crc.evaluate(Mk[te], S, y[te], ths, thu))
                m150 = Mk[te, -1] > 0; yt = y[te]                # conventional: threshold 0 on the logit (p = 0.5) at the last instant
                rec((arch, "raw150", 0), dict(fdr=((m150) & yt).sum() / max(yt.sum(), 1), far=((~m150) & ~yt).sum() / max((~yt).sum(), 1), t_mean=150.0, acc=(m150 != yt).mean()))
        print("rep", r, round(time.time() - t0), {a: (round(float(np.mean([e["fdr"] for e in res[(a, "crc", 0.05)][-K:]])), 3), round(float(np.mean([e["far"] for e in res[(a, "crc", 0.05)][-K:]])), 3),
              round(float(np.mean([e["t_mean"] for e in res[(a, "crc", 0.05)][-K:]])))) for a in archs}, flush=True)
        pickle.dump(dict(res={k: summarize(v) for k, v in res.items()}, info=info), open("dl_results.pkl", "wb"))
if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]), (sys.argv[3] if len(sys.argv) > 3 else "gru,transformer,gnn").split(","))
