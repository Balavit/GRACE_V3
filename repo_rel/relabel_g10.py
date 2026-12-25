"""Recompute labels and margin targets with the equivalent machine G10 (last generator) excluded from the 360-degree separation criterion (reviewer item R1-C7).
usage: python relabel_g10.py <src_dir> <dst_dir> [index_of_excluded_generator]   (dmax, tsi and unstable are recomputed; t_loss is left unchanged and is not used by the experiments; writes relabelled copies of the simulation records; the source is not changed)"""
import sys, os, glob, pickle, numpy as np
src, dst = sys.argv[1], sys.argv[2]; ex = int(sys.argv[3]) if len(sys.argv) > 3 else 9
os.makedirs(dst, exist_ok=True); DT, POST = 0.01, 3.0; nchg = 0; n = 0
for f in sorted(glob.glob(f"{src}/s*.pkl")):
    r = pickle.load(open(f, "rb"))
    if r is not None and "error" not in r:
        D, grid, tc = r["delta"].astype(float), r["t"].astype(float), r["tc"]
        live = [j for j in range(D.shape[1]) if j != ex and j != r.get("trip_pos")]
        sep = np.degrees(D[:, live].max(1) - D[:, live].min(1)); post = grid >= tc - 1e-9
        dmax = float(sep[post].max()) if post.any() else float(sep.max())
        old = r["unstable"]; r["dmax"] = dmax; r["tsi"] = float((360 - dmax) / (360 + dmax)); r["unstable"] = bool((dmax >= 360.0) or r["stopped"])
        nchg += int(old != r["unstable"]); n += 1
    pickle.dump(r, open(f"{dst}/{os.path.basename(f)}", "wb"))
print("records", n, "labels changed", nchg)
