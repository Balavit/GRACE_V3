"""Residual gate calibrated on NOISY windows (reviewer items R1-D7 / R2-m8).  The gate threshold of exp_robust.py is the 99th percentile of the residual of noise-free
calibration windows; here it is also set on calibration windows that carry the nominal PMU noise (spec ("noise", 1.0)), which is what a deployed gate would see.
Reported per degradation: FDR / FAR / mean decision time of the gated rule (predictor and CRC thresholds as in exp_robust.py: calibrated on clean windows, alpha = 0.05) and
the AUROC of the residual detector against reference windows with nominal noise (instead of noise-free reference windows).
usage: python exp_gate_recal.py <reps> [outfile]"""
import sys, numpy as np, pickle, time
from sklearn.metrics import roc_auc_score
from lib import *
import crc
from exp_robust import SPECS, resid_score, gated_eval

def main(reps, outf="gate_recal_results.pkl"):
    ctx = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < 3600, gov=True); y = ctx.y; recs = ctx.R; out = {}
    Kfull = ctx.R[0]["Sn"] / (0.05 * 100.0); Kz = np.zeros(ctx.ng); Ks = (("const", Kz), ("droop", Kfull), ("gov", ctx.Kg))
    sc = lambda DS: {nm: np.stack([resid_score(DS[W]["X"][..., :3], ctx.M, K) for W in WINDOWS], 1) for nm, K in Ks}
    for r in range(reps):
        t0 = time.time(); rs = np.random.RandomState(1000 + r)
        tr_lines, un_lines = line_partition(ctx, rs, 19); tr_idx, _ = train_split(ctx, rs, tr_lines)
        nets = Nets(ctx, tr_idx, seed=r); S = nets.S; Mc = nets.margins(ctx)
        pool = ctx.idx(np.isin(ctx.line, un_lines)); pp = rs.permutation(pool); cal, te = pp[:len(pp) // 2], pp[len(pp) // 2:]
        ths, thu = crc.calibrate(Mc[cal], S, y[cal], 0.05, 0.05)
        s_clean = sc(ctx.DS); th_clean = {nm: np.quantile(s[cal], 0.99, axis=0) for nm, s in s_clean.items()}
        rng = np.random.RandomState(77 + r); DSn = {W: build(recs, W, corrupt_spec=("noise", 1.0), rng=rng) for W in WINDOWS}
        s_noisy = sc(DSn); th_noisy = {nm: np.quantile(s[cal], 0.99, axis=0) for nm, s in s_noisy.items()}
        Mn = nets.margins(ctx, DSn); R_ = {}
        R_["nominal_noise"] = {nm: dict(gate_cleancal=gated_eval(Mn[te], S, y[te], ths, thu, s_noisy[nm][te] > th_clean[nm]),
                                        gate_noisycal=gated_eval(Mn[te], S, y[te], ths, thu, s_noisy[nm][te] > th_noisy[nm]),
                                        flag_cleancal=float((s_noisy[nm][te] > th_clean[nm]).any(1).mean()), flag_noisycal=float((s_noisy[nm][te] > th_noisy[nm]).any(1).mean())) for nm in s_noisy}
        R_["nominal_noise"]["ungated"] = crc.evaluate(Mn[te], S, y[te], ths, thu)
        for spec in SPECS:
            rng = np.random.RandomState(177 + r)
            # a degradation is applied on top of the nominal PMU noise (except "noise", which sets the noise level itself)
            DSx = {W: build(recs, W, corrupt_spec=spec, rng=rng) if spec[0] == "noise" else build(recs, W, noise=(0.01, 0.01, 0.02), corrupt_spec=spec, rng=rng) for W in WINDOWS}
            sx = sc(DSx); Mx = nets.margins(ctx, DSx); ent = dict(ungated=crc.evaluate(Mx[te], S, y[te], ths, thu))
            for nm in sx:
                ent[nm] = dict(gate_cleancal=gated_eval(Mx[te], S, y[te], ths, thu, sx[nm][te] > th_clean[nm]), gate_noisycal=gated_eval(Mx[te], S, y[te], ths, thu, sx[nm][te] > th_noisy[nm]),
                               auc_cleanref=[roc_auc_score(np.r_[np.zeros(len(te)), np.ones(len(te))], np.r_[s_clean[nm][te, k], sx[nm][te, k]]) for k in range(4)],
                               auc_noisyref=[roc_auc_score(np.r_[np.zeros(len(te)), np.ones(len(te))], np.r_[s_noisy[nm][te, k], sx[nm][te, k]]) for k in range(4)])
            R_[spec] = ent
        out[r] = R_; pickle.dump(out, open(outf, "wb"))
        g = R_["nominal_noise"]["gov"]; print("rep", r, round(time.time() - t0), "nominal noise: ungated far %.3f | gate clean-cal far %.3f fdr %.3f | gate noisy-cal far %.3f fdr %.3f" % (
            R_["nominal_noise"]["ungated"]["far"], g["gate_cleancal"]["far"], g["gate_cleancal"]["fdr"], g["gate_noisycal"]["far"], g["gate_noisycal"]["fdr"]), flush=True)
if __name__ == "__main__": main(int(sys.argv[1]), *(sys.argv[2:3]))
