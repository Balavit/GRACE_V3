"""M6: pooled late-instability miss rate with a partition-level CI, from stored margins (no retraining).
usage: python3 -I m6_late.py <repo_dir>"""
import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, sys.argv[1])
import safe_pickle, numpy as np, crc
repo = sys.argv[1]; rng = np.random.default_rng(1)
P = safe_pickle.load(f"{repo}/stats_ieee39.pkl"); F = safe_pickle.load(f"{repo}/fail_results.pkl")
y = P["ctx_meta"]["y"]; assert (F["y"] == y).all()
tl = F["attr"]["t_loss"]; late = y & (tl > 1.0); mid = y & (tl > 0.6) & (tl <= 1.0)
print("late cases in data set:", late.sum(), " mid:", mid.sum(), " unstable:", y.sum())
res = []   # per partition: (late_miss, late_n, mid_miss, mid_n) pooled over 100 splits
for o in P["outs"]:
    Mk, S, pool = o["Mk"].astype(float), o["S"], o["pool"]; rs = np.random.RandomState(7000 + o["rep"])
    lm = ln = mm = mn = 0
    for _ in range(100):
        pp = rs.permutation(pool); cal, te = pp[:len(pp)//2], pp[len(pp)//2:]
        ths, thu = crc.calibrate(Mk[cal], S, y[cal], 0.05, 0.05); dec, _, _ = crc.decide(Mk[te], S, ths, thu)
        d0 = dec == 0
        lm += (d0 & late[te]).sum(); ln += late[te].sum(); mm += (d0 & mid[te]).sum(); mn += mid[te].sum()
    res.append((lm, ln, mm, mn))
R = np.array(res, float)
def pooled(idx, a, b): return R[idx, a].sum() / R[idx, b].sum()
def boot(a, b, idx, B=4000):
    idx = np.array(idx); v = [pooled(idx[rng.integers(0, len(idx), len(idx))], a, b) for _ in range(B)]; return np.percentile(v, [2.5, 97.5])
for name, idx in [("all 40 partitions", range(40)), ("first 10 partitions", range(10)), ("partitions 10-39", range(10, 40))]:
    idx = list(idx)
    print(f"{name}: late FDR {100*pooled(idx,0,1):.1f}% [{100*boot(0,1,idx)[0]:.1f}, {100*boot(0,1,idx)[1]:.1f}]   mid(0.6-1.0 s) FDR {100*pooled(idx,2,3):.1f}% [{100*boot(2,3,idx)[0]:.1f}, {100*boot(2,3,idx)[1]:.1f}]")
pl = R[:, 0] / R[:, 1]; print("per-partition late FDR: min %.1f  median %.1f  max %.1f  SD %.1f (pp)" % (100*pl.min(), 100*np.median(pl), 100*pl.max(), 100*pl.std(ddof=1)))
# how many distinct late cases fall in the unseen pool of each partition (explains partition-to-partition variability)
npool = np.array([late[o["pool"]].sum() for o in P["outs"]]); print("late cases in unseen pool per partition: min %d median %d max %d" % (npool.min(), np.median(npool), npool.max()))
L = safe_pickle.load(f"{repo}/late_results.pkl"); l4 = L[4]["miss_late"].reshape(-1, 100) if len(L[4]["miss_late"]) % 100 == 0 else None
if l4 is not None: print("stored 4-instant late-miss (Table 18 top row), 10 partitions: mean %.1f%%" % (100*np.nanmean(l4)), " per-partition range %.1f-%.1f" % (100*np.nanmin(np.nanmean(l4,1)), 100*np.nanmax(np.nanmean(l4,1))))
