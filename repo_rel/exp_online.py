"""Online / adaptive calibration for operating-condition shift (extension of Section 5.3).
Stream of unseen-line contingencies from a shifted family; labels of past events become known after a delay d (events).
Methods: static (calibrated on base data), ACI (adaptive threshold update  th <- th + g (1{miss} - alpha)),
         pooled online recalibration (base calibration set + all revealed shifted cases), rolling (last n revealed unstable cases + base).
usage: python exp_online.py <reps> <streams_per_rep>"""
import sys, numpy as np, pickle, time
from lib import *
import crc
from exp_shift import FAMS
ALPHA = 0.05

def decide_vec(Mk, S, ths, thu):
    n, K = Mk.shape; dec = np.ones(n, int); step = np.full(n, K - 1); und = np.ones(n, bool)
    for k in range(K):
        o = und.copy(); st = o & (Mk[:, k] - ths * S[k] > 0); un = o & ~st & (Mk[:, k] + thu * S[k] < 0)
        dec[st] = 0; dec[un] = 1; step[st | un] = k; und[st | un] = False
    return dec, step

def run_stream(M, S, y, thu, c, c_base, scale, d, method, gam=0.0, nroll=80):
    """returns per-case threshold used.  c: critical values of the stream's cases (valid for unstable ones)."""
    n = len(y); th = np.zeros(n); th0 = crc.thr_crc(c_base, ALPHA)
    cur = th0
    for t in range(n):
        known = t - d                                   # cases 0..known-1 are labelled
        if method == "static": cur = th0
        elif method == "aci":
            pass                                        # updated incrementally below
        elif method == "pooled":
            cs = c[:max(known, 0)][y[:max(known, 0)]]; cur = crc.thr_crc(np.r_[c_base, cs], ALPHA)
        elif method == "rolling":
            cs = c[:max(known, 0)][y[:max(known, 0)]][-nroll:]; cur = crc.thr_crc(np.r_[c_base[:max(0, 40 - len(cs))], cs], ALPHA) if len(cs) + 40 >= 19 else th0
        th[t] = cur
        if method == "aci":
            j = t - d                                   # label of case j arrives now
            if j >= 0 and y[j]: cur = max(0.0, cur + gam * scale * ((c[j] > th[j]) - ALPHA))
    return th

def main(reps, NS):
    base = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < 3600, gov=True)
    fams = {f: Ctx([f"sims_ieee39_{f}"], gov=True) for f in FAMS}
    res = {}
    def rec(k, v): res.setdefault(k, []).append(v)
    for r in range(reps):
        t0 = time.time(); rs = np.random.RandomState(1000 + r)
        tr_lines, un_lines = line_partition(base, rs, 19); tr_idx, _ = train_split(base, rs, tr_lines)
        nets = Nets(base, tr_idx, seed=r); S = nets.S; Mb = nets.margins(base)
        pool = base.idx(np.isin(base.line, un_lines)); Mf = {f: nets.margins(c) for f, c in fams.items()}
        P = {f: c.idx(np.isin(c.line, un_lines)) for f, c in fams.items()}
        for s in range(NS):
            pp = rs.permutation(pool); cal, te0 = pp[:len(pp) // 2], pp[len(pp) // 2:]
            ths0, thu = crc.calibrate(Mb[cal], S, base.y[cal], ALPHA, 0.05)
            c_base = crc.crit_dismiss(Mb[cal][base.y[cal]], S, thu); scale = float(np.quantile(c_base, 0.95)) + 1e-9
            streams = {f: (Mf[f][rs.permutation(P[f])], fams[f].y[rs.permutation(P[f])]) for f in FAMS}
            for f in FAMS:                              # same permutation for M and y
                pr = rs.permutation(P[f]); streams[f] = (Mf[f][pr], fams[f].y[pr])
            pr0 = te0[:120]; pf = rs.permutation(P["ops"])
            streams["base->ops"] = (np.vstack([Mb[pr0], Mf["ops"][pf]]), np.r_[base.y[pr0], fams["ops"].y[pf]])
            for nm, (M, y) in streams.items():
                c = crc.crit_dismiss(M, S, thu); nn = len(y); half = nn // 2
                for d in (0, 50):
                    for meth, g in (("static", 0), ("aci", 0.05), ("aci", 0.2), ("pooled", 0), ("rolling", 0)):
                        th = run_stream(M, S, y, thu, c, c_base, scale, d, meth, g)
                        dec, step = decide_vec(M, S, th, thu); u = y; st = ~y
                        miss = (dec == 0) & u
                        e = dict(fdr=miss.sum() / max(u.sum(), 1), far=((dec == 1) & st).sum() / max(st.sum(), 1), t_mean=float((np.array(WINDOWS)[step] * 10.0).mean()),
                                 fdr_h2=miss[half:].sum() / max(u[half:].sum(), 1), n_unst=int(u.sum()))
                        rec((nm, d, meth if meth != "aci" else f"aci{g}"), e)
        print("rep", r, round(time.time() - t0), {k: round(float(np.mean([e["fdr"] for e in res[k][-NS:]])), 3) for k in res if k[1] == 0 and k[0] in ("ops", "dispatch")}, flush=True)
        pickle.dump({k: summarize(v) for k, v in res.items()}, open("online_results.pkl", "wb"))
if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]))
