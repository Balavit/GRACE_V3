"""M6: hierarchical (partition -> split) bootstrap on STORED per-split results (no retraining).
usage: python3 -I m6_hier_boot.py <repo_dir>"""
import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safe_pickle, numpy as np
repo = sys.argv[1]
rng = np.random.default_rng(0)
P = safe_pickle.load(f"{repo}/stats_ieee39.pkl")

def mats(key):
    return np.stack([o["res"][key]["fdr"] for o in P["outs"] if key in o["res"]])   # (partitions, splits)

def hier_boot(M, B=4000, level="hier"):
    R, S = M.shape; out = np.empty(B)
    for b in range(B):
        r = rng.integers(0, R, R)
        if level == "partition": out[b] = M[r].mean()                      # splits averaged (current paper)
        else:
            s = rng.integers(0, S, (R, S)); out[b] = np.take_along_axis(M[r], s, 1).mean()
    return np.percentile(out, [2.5, 97.5])

def var_components(M):
    R, S = M.shape; pm = M.mean(1)
    within = M.var(1, ddof=1).mean(); between = pm.var(ddof=1) - within / S
    return dict(between_sd=np.sqrt(max(between, 0)), within_sd=np.sqrt(within), icc=max(between, 0) / (max(between, 0) + within))

def exceed_ci(M, a=0.05, B=4000):
    """share of splits with FDR>alpha, cluster bootstrap over partitions (the quantity quoted as '40 % of splits')"""
    R = M.shape[0]; e = (M > a).mean(1)
    bs = np.array([e[rng.integers(0, R, R)].mean() for _ in range(B)])
    return e.mean(), np.percentile(bs, [2.5, 97.5])

for key, name in [(("A", "crc", 0.05), "Protocol A CRC"), (("B", "crc", 0.05), "Protocol B CRC"), (("A", "pac", 0.05), "Protocol A PAC"),
                  (("A", "emp", 0.05), "Protocol A empirical"), (("B", "naive", 0.05), "Protocol B train-line cal") ]:
    try: M = mats(key)
    except Exception as e: print(name, "missing", e); continue
    print(f"\n{name}  partitions={M.shape[0]} splits={M.shape[1]}  mean FDR={100*M.mean():.2f}%")
    print("  partition-only 95%% CI (as in current paper): [%.2f, %.2f]" % tuple(100 * hier_boot(M, level="partition")))
    print("  hierarchical (partition+split) 95%% CI      : [%.2f, %.2f]" % tuple(100 * hier_boot(M)))
    vc = var_components(M); print("  SD between partitions %.2f pp | SD of a single split within a partition %.2f pp | ICC %.2f" % (100 * vc["between_sd"], 100 * vc["within_sd"], vc["icc"]))
    m, ci = exceed_ci(M); print("  share of splits with FDR>5%%: %.1f%% (cluster-bootstrap 95%% CI [%.1f, %.1f])" % (100 * m, 100 * ci[0], 100 * ci[1]))
    # approximate prediction interval for ONE new split (new partition, new split)
    tot = np.sqrt(vc["between_sd"] ** 2 + vc["within_sd"] ** 2); print("  one-deployment spread (mean +/- 1.96 total SD): [%.1f, %.1f]%%" % (100 * (M.mean() - 1.96 * tot), 100 * (M.mean() + 1.96 * tot)))
