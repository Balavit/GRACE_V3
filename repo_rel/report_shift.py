import pickle, numpy as np
from report_stats import boot_ci
S = pickle.load(open("shift_results.pkl", "rb"))
FAMS = ["base", "dispatch", "topology", "weak", "sevtau", "ops"]
METH = ["none", "weighted", "recal25", "recal50", "recal100", "shift_only"]
def rows(S, reps_len=100):
    out = {}
    for (f, m), v in S.items():
        n = len(v["fdr"]) // reps_len
        per = lambda k: v[k][:n * reps_len].reshape(n, reps_len).mean(1)
        fd = per("fdr"); out[(f, m)] = dict(fdr=fd.mean(), ci=boot_ci(fd), far=per("far").mean(), t=per("t_mean").mean(), nU=per("n_unst").mean(), miss=per("miss").mean(), n=n,
                                           share_gt=float((v["fdr"] > 0.05 + 1e-12).mean()), und=per("und").mean())
    return out
if __name__ == "__main__":
    R = rows(S)
    for f in FAMS:
        for m in METH:
            if (f, m) in R:
                r = R[(f, m)]; print(f"{f:9s}{m:11s} FDR {100*r['fdr']:5.1f} [{100*r['ci'][0]:5.1f},{100*r['ci'][1]:5.1f}] FAR {100*r['far']:5.1f} t {r['t']:5.0f} nU {r['nU']:5.0f} miss {r['miss']:5.1f} reps {r['n']}")
