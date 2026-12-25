"""Other disturbance types (extension of Section 5.3): multi-line clearing, load shedding at clearing, generator trip at clearing.
(a) predictor + calibration on the base distribution (three-phase fault, single line tripped), tested on each new family (unseen lines);
(b) recalibration with m labelled cases of the new family; (c) predictor trained and calibrated on the mixture of base and the three new families.
usage: python exp_dist.py <reps> <splits>"""
import sys, numpy as np, pickle, time
from lib import *
import crc
FAMS = ["multiline", "loadtrip", "gentrip"]
def main(reps, K):
    base = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < 3600, gov=True)
    fams = {f: Ctx([f"sims_ieee39_{f}"], gov=True) for f in FAMS}
    print("base", base.n, base.y.mean().round(3), {f: (c.n, c.y.mean().round(3)) for f, c in fams.items()}, flush=True)
    mix = Ctx(["sims"] + [f"sims_ieee39_{f}" for f in FAMS], flt=lambda r: (r["_src"] != "sims") or r["sc"]["id"] < 3600, gov=True)
    res = {}
    def rec(k, v): res.setdefault(k, []).append(v)
    for r in range(reps):
        t0 = time.time(); rs = np.random.RandomState(1000 + r)
        tr_lines, un_lines = line_partition(base, rs, 19); tr_idx, _ = train_split(base, rs, tr_lines)
        nets = Nets(base, tr_idx, seed=r); S = nets.S; Mb = nets.margins(base); pool = base.idx(np.isin(base.line, un_lines))
        Mf = {f: nets.margins(c) for f, c in fams.items()}; P = {f: c.idx(np.isin(c.line, un_lines)) for f, c in fams.items()}
        # mixture predictor (same line partition)
        mtr_lines = tr_lines; mtr = mix.idx(np.isin(mix.line, mtr_lines)); mtr = rs.permutation(mtr)[:int(0.85 * len(mtr))]
        nm = Nets(mix, mtr, seed=r); Mm = nm.margins(mix); Sm = nm.S; mpool = mix.idx(np.isin(mix.line, un_lines)); fam = mix.family
        for k in range(K):
            pp = rs.permutation(pool); cal, te0 = pp[:len(pp) // 2], pp[len(pp) // 2:]
            ths, thu = crc.calibrate(Mb[cal], S, base.y[cal], 0.05, 0.05)
            rec(("base", "none"), crc.evaluate(Mb[te0], S, base.y[te0], ths, thu))
            for f in FAMS:
                c = fams[f]; Pf = P[f]
                rec((f, "none"), crc.evaluate(Mf[f][Pf], S, c.y[Pf], ths, thu))
                pf = rs.permutation(Pf)
                for m in (50, 100):
                    sh, tt = pf[:m], pf[m:]
                    t3, u3 = crc.calibrate(np.vstack([Mb[cal], Mf[f][sh]]), S, np.r_[base.y[cal], c.y[sh]], 0.05, 0.05)
                    rec((f, f"recal{m}"), crc.evaluate(Mf[f][tt], S, c.y[tt], t3, u3))
            pm = rs.permutation(mpool); mc, mt = pm[:len(pm) // 2], pm[len(pm) // 2:]
            t5, u5 = crc.calibrate(Mm[mc], Sm, mix.y[mc], 0.05, 0.05)
            rec(("all", "mixture"), crc.evaluate(Mm[mt], Sm, mix.y[mt], t5, u5))
            for f in ["base"] + FAMS:
                m_ = mt[fam[mt] == f]
                if len(m_): rec((f, "mixture"), crc.evaluate(Mm[m_], Sm, mix.y[m_], t5, u5))
        print("rep", r, round(time.time() - t0), {f: round(float(np.mean([e["fdr"] for e in res[(f, "none")][-K:]])), 3) for f in ["base"] + FAMS},
              {f: round(float(np.mean([e["fdr"] for e in res[(f, "mixture")][-K:]])), 3) for f in ["base"] + FAMS}, flush=True)
        pickle.dump({k: summarize(v) for k, v in res.items()}, open("dist_results.pkl", "wb"))
if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]))
