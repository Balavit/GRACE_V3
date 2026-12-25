import pickle, numpy as np
from scipy import stats
import crc

def ratio_ci(num, den, n=3000, seed=0):
    rs = np.random.RandomState(seed); k = len(num)
    if k == 0 or den.sum() == 0: return np.nan, (np.nan, np.nan)
    idx = rs.randint(0, k, (n, k)); r = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
    return num.sum() / den.sum(), tuple(np.percentile(r, [2.5, 97.5]))

def classes(F, method="crc"):
    a = F["acc"][method]; y = F["y"]; A = F["attr"]; used = a["cnt"] > 0
    out = {}
    def add(group, label, mask, field="dism"):
        m = mask & used
        if m.sum() == 0: return
        p, ci = ratio_ci(a[field][m], a["cnt"][m]); out.setdefault(group, []).append((label, int(m.sum()), p, ci, float(a["tsum"][m].sum() / a["cnt"][m].sum())))
    U = y; tl = A["t_loss"]
    for lo, hi, lb in ((0, .3, "< 0.3 s"), (.3, .6, "0.3-0.6 s"), (.6, 1.0, "0.6-1.0 s"), (1.0, 9, "> 1.0 s")): add("Time to loss of synchronism", lb, U & (tl >= lo) & (tl < hi))
    nc = A["n_crit"]
    add("Separating machine group", "single machine", U & (nc == 1)); add("Separating machine group", "two machines", U & (nc == 2)); add("Separating machine group", ">= 3 machines", U & (nc >= 3))
    crit = A["crit"]
    for g in sorted(set(c for c, u in zip(crit, U) if u and len(c) in (1, 2))):
        m = np.array([c == g for c in crit]) & U
        if (m & used).sum() >= 25: add("Critical group (G = generator number)", "+".join(f"G{i+1}" for i in g), m)
    tau = F["tau"]; q = np.quantile(tau, [1 / 3, 2 / 3])
    add("Fault clearing time", f"short (< {q[0]*1000:.0f} ms)", U & (tau < q[0])); add("Fault clearing time", f"medium", U & (tau >= q[0]) & (tau < q[1])); add("Fault clearing time", f"long (>= {q[1]*1000:.0f} ms)", U & (tau >= q[1]))
    lam = F["lam"]; q = np.quantile(lam, [1 / 3, 2 / 3])
    add("Loading", f"light (< {q[0]:.2f})", U & (lam < q[0])); add("Loading", "medium", U & (lam >= q[0]) & (lam < q[1])); add("Loading", f"heavy (>= {q[1]:.2f})", U & (lam >= q[1]))
    dm = A["dmax"]
    for lo, hi, lb in ((0, 120, "< 120 deg"), (120, 170, "120-170 deg"), (170, 360, ">= 170 deg (marginally stable)")): add("False alarm by max. separation of stable cases", lb, (~U) & (dm >= lo) & (dm < hi), "alarm")
    return out

if __name__ == "__main__":
    F = pickle.load(open("fail_results.pkl", "rb"))
    for meth in ("crc", "pac"):
        print("=====", meth)
        for g, rows in classes(F, meth).items():
            print(g)
            for lb, n, p, ci, t in rows: print(f"   {lb:38s} n={n:4d}  {100*p:5.1f}% [{100*ci[0]:5.1f},{100*ci[1]:5.1f}]  t={t:.0f} ms")
    # per-line FDR
    a = F["acc"]["crc"]; y = F["y"]; lines = F["line"]; res = []
    for ln in sorted(set(lines)):
        m = (lines == ln) & y & (a["cnt"] > 0)
        if m.sum() >= 10:
            p, ci = ratio_ci(a["dism"][m], a["cnt"][m]); res.append((ln, int(m.sum()), p, ci))
    ps = np.array([r[2] for r in res]); print("lines", len(res), "FDR>5% (point)", (ps > .05).sum(), "CI lower >5%", sum(r[3][0] > .05 for r in res), "max", ps.max().round(3), "median", np.median(ps).round(3))
    for m in ("crc", "mond_tau", "mond_lam", "mond_both", "pac"):
        ov = F["overall"][m]; print(m, "overall FDR mean", ov.mean().round(4), "exceed", (ov > .05).mean().round(2))
