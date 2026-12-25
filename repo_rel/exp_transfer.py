"""ANDES -> PowerFactory transfer (reviewer item R1-A2).  Margin networks are trained on ANDES contingencies only and applied to the independent PowerFactory data set
(Sokolovic, DOI 10.17632/p992nhb8ss.1) without retraining.  Harmonisation (both data sets: 10 generators of the IEEE 39-bus system, 100 frames/s, COI-referenced angle in rad,
100*(speed-1), electrical power in p.u. on 100 MVA):
  * frame offset: the first PowerFactory frame is 10 ms AFTER clearing, the first ANDES frame is AT clearing; ANDES windows therefore start at the second post-clearing frame;
  * power channel: PowerFactory gives P - P(first frame); the ANDES channel is re-referenced to the first frame of the window in the same way;
  * decision instants of 3, 6, 10 and 14 frames (30, 60, 100 and 140 ms after the first frame) in both data sets.
Two readings per partition (8 partitions x 20 ANDES splits, alpha = 5%):
  frozen        thresholds calibrated on ANDES calibration lines, applied to all PowerFactory contingencies;
  recalibrated  same networks, thresholds calibrated on a random half of the PowerFactory contingencies (exchangeable within PowerFactory), evaluated on the other half.
usage: python exp_transfer.py <reps> <splits> [pf_path]   (the PowerFactory pickle is read with a restricted unpickler)"""
import os, sys, io, pickle, time, numpy as np
os.environ["GRACE_WINDOWS"] = "4,7,11,15"
ALLOW = ("numpy", "pandas", "collections", "copyreg", "datetime", "dateutil", "_codecs")
class _U(pickle.Unpickler):
    def find_class(self, m, n):
        if (m.split(".")[0] in ALLOW or (m, n) in [("builtins", "object"), ("builtins", "slice"), ("builtins", "set"), ("builtins", "frozenset"), ("builtins", "range"), ("builtins", "complex"), ("builtins", "bytearray")]) and not n.startswith("__") and n not in ("eval", "exec", "system", "popen"):
            return super().find_class(m, n)
        raise pickle.UnpicklingError("blocked %s.%s" % (m, n))
_orig_load = pickle.load
pickle.load = lambda f, *a, **k: _U(f).load() if hasattr(f, "read") else _orig_load(f, *a, **k)
from sklearn.metrics import roc_auc_score
import data
from lib import *
import crc
from pf_adapter import PFCtx
NEW = [3, 6, 10, 14]

def harmonise(ctx):
    """ANDES context -> windows of NEW frames starting at the second post-clearing frame, power re-referenced to the first window frame."""
    X15 = ctx.DS[15]["X"].copy(); DSn = {}
    for W in NEW:
        D = dict(ctx.DS[15]); X = X15[:, 1:W + 1].copy(); X[..., 2] -= X[:, :1, :, 2]; D["X"] = X; DSn[W] = D
    ctx.DS = DSn
def main(reps, nsplit, pf_path=None, outf="transfer_results.pkl"):
    if pf_path: os.environ["GRACE_PF_PATH"] = pf_path
    ctx = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < 3600, gov=True); harmonise(ctx); WINDOWS[:] = NEW      # WINDOWS is the list shared by lib/data
    pf = PFCtx(pf_path) if pf_path else PFCtx(); y, ypf = ctx.y, pf.y; out = {}
    print("ANDES n", ctx.n, "unstable %.3f" % y.mean(), "| PF n", pf.n, "unstable %.3f" % ypf.mean(), flush=True)
    for r in range(reps):
        t0 = time.time(); rs = np.random.RandomState(1000 + r)
        tr_lines, un_lines = line_partition(ctx, rs, 19); tr_idx, _ = train_split(ctx, rs, tr_lines); pool = ctx.idx(np.isin(ctx.line, un_lines))
        nets = Nets(ctx, tr_idx, seed=r); S = nets.S; Ma = nets.margins(ctx); Mp = nets.margins(pf, pf.DS)
        auc_a = [roc_auc_score(y[pool], -Ma[pool, k]) for k in range(4)]; auc_p = [roc_auc_score(ypf, -Mp[:, k]) for k in range(4)]
        acc_a = [float(((Ma[pool, k] < 0) == y[pool]).mean()) for k in range(4)]; acc_p = [float(((Mp[:, k] < 0) == ypf).mean()) for k in range(4)]
        fro, rec, ref = [], [], []
        for k in range(nsplit):
            pp = rs.permutation(pool); cal, te = pp[:len(pp) // 2], pp[len(pp) // 2:]
            ths, thu = crc.calibrate(Ma[cal], S, y[cal], 0.05, 0.05)
            ref.append(crc.evaluate(Ma[te], S, y[te], ths, thu)); fro.append(crc.evaluate(Mp, S, ypf, ths, thu))
            q = rs.permutation(pf.n); c2, t2 = q[:pf.n // 2], q[pf.n // 2:]
            th2s, th2u = crc.calibrate(Mp[c2], S, ypf[c2], 0.05, 0.05); rec.append(crc.evaluate(Mp[t2], S, ypf[t2], th2s, th2u))
        out[r] = dict(auc_andes=auc_a, auc_pf=auc_p, acc_andes=acc_a, acc_pf=acc_p, andes_heldout=ref, frozen=fro, recal=rec)
        pickle.dump(out, open(outf, "wb")); m = lambda L, f: np.mean([e[f] for e in L])
        print("rep", r, round(time.time() - t0), "AUROC pf", np.round(auc_p, 3), "| frozen FDR %.3f FAR %.3f t %.0f | recal FDR %.3f FAR %.3f t %.0f" % (m(fro, "fdr"), m(fro, "far"), m(fro, "t_mean"), m(rec, "fdr"), m(rec, "far"), m(rec, "t_mean")), flush=True)
if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:4])
