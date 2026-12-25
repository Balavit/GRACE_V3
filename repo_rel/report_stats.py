"""Tables from the repeated-pipeline experiment (stats_<name>.pkl)."""
import sys, pickle, numpy as np
from scipy import stats
import crc

def boot_ci(x, n=4000, seed=0, q=(2.5, 97.5)):
    x = np.asarray(x, float); rs = np.random.RandomState(seed)
    m = x[rs.randint(0, len(x), (n, len(x)))].mean(1); return tuple(np.percentile(m, q))

def per_rep(outs, key, field):
    """mean of `field` over the splits within each repetition -> array over repetitions"""
    return np.array([o["res"][key][field].mean() for o in outs if key in o["res"]])

def summarize_method(outs, proto, method, alpha):
    key = (proto, method, alpha)
    outs = [o for o in outs if key in o["res"]]
    if not outs: return None
    f = lambda fld: np.array([o["res"][key][fld].mean() for o in outs])
    fdr = f("fdr"); ci = boot_ci(fdr)
    allsplit = np.concatenate([o["res"][key]["fdr"] for o in outs])
    d = dict(n_rep=len(outs), fdr=fdr.mean(), fdr_ci=ci, fdr_sd=fdr.std(ddof=1) if len(fdr) > 1 else np.nan,
             far=f("far").mean(), t=f("t_mean").mean(), und=f("und").mean() if "und" in outs[0]["res"][key] else np.nan,
             n_unst=f("n_unst").mean(), miss=f("miss").mean(),
             exceed=float((allsplit > alpha + 1e-12).mean()), reps_ok=float((fdr <= alpha + 1e-12).mean()),
             p_le_alpha=float(stats.ttest_1samp(fdr, alpha, alternative="greater").pvalue) if len(fdr) > 2 and fdr.std() > 0 else np.nan)
    return d

def paired(outs, proto, m1, m2, alpha, field):
    """paired difference m1 - m2 over repetitions (same partitions, same splits)"""
    a = per_rep([o for o in outs if (proto, m1, alpha) in o["res"] and (proto, m2, alpha) in o["res"]], (proto, m1, alpha), field)
    b = per_rep([o for o in outs if (proto, m1, alpha) in o["res"] and (proto, m2, alpha) in o["res"]], (proto, m2, alpha), field)
    d = a - b; ci = boot_ci(d)
    p = stats.wilcoxon(a, b).pvalue if len(d) > 5 and np.any(d != 0) else np.nan
    return dict(diff=d.mean(), ci=ci, p=p, n=len(d))

if __name__ == "__main__":
    P = pickle.load(open(sys.argv[1], "rb")); outs = P["outs"]
    print("reps", len(outs))
    for proto in ("A", "B"):
        for m in ("crc", "emp", "marginal", "pac", "fixed150", "naive", "cluster", "ta_cons", "ta_cons_tuned", "ta_ens_emp", "grace_ens"):
            s = summarize_method(outs, proto, m, 0.05)
            if s: print(proto, f"{m:14s}", f"n={s['n_rep']:2d} FDR {100*s['fdr']:.2f} [{100*s['fdr_ci'][0]:.2f},{100*s['fdr_ci'][1]:.2f}] FAR {100*s['far']:.2f} t {s['t']:.0f} und {100*s['und']:.1f} nU {s['n_unst']:.0f} miss {s['miss']:.1f} exceed {100*s['exceed']:.0f}% repsOK {100*s['reps_ok']:.0f}%")
