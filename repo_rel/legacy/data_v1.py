"""Build windowed datasets from simulation records."""
import numpy as np, pickle, glob
DT, WB = 0.01, 2 * np.pi * 60
WINDOWS = [3, 6, 10, 15]          # samples after clearing: 30, 60, 100, 150 ms
H = 25                            # forecast horizon (samples) = 0.25 s

def load_all(path="sims"):
    recs = []
    for f in sorted(glob.glob(f"{path}/s*.pkl")):
        try:
            r = pickle.load(open(f, "rb"))
        except Exception:
            continue
        if r is None or "error" in r: continue
        recs.append(r)
    return recs

def build(recs, W, noise=None, rng=None):
    """Return inputs X (N, W, 10, 3), Pm0 (N,10), targets: tsi, y (N,H,10,3), mask (N,H), meta."""
    Xs, P, T, Y, Mk, meta = [], [], [], [], [], []
    for r in recs:
        M = r["M"]; Mt = M.sum()
        d = r["delta"].astype(float); w = r["omega"].astype(float) - 1.0; te = r["te"].astype(float)
        pm0 = te[5]                                    # pre-fault electrical power = Pm estimate
        dc = d - (d * M).sum(1, keepdims=True) / Mt    # COI-referenced angle
        i0 = int(np.ceil(r["tc"] / DT - 1e-6))
        n = len(r["t"])
        if i0 + W > n: continue
        x = np.stack([dc, 100 * w, te - pm0], -1)       # (n,10,3)
        win = x[i0:i0 + W].copy()
        if noise is not None:
            win[..., 0] += rng.normal(0, noise[0], win[..., 0].shape)
            win[..., 1] += rng.normal(0, noise[1], win[..., 1].shape)
            win[..., 2] += rng.normal(0, noise[2], win[..., 2].shape)
        y = np.zeros((H + 1, 10, 3)); m = np.zeros(H + 1)
        seg = x[i0 + W - 1:i0 + W + H]; y[:len(seg)] = seg; m[:len(seg)] = 1
        Xs.append(win); P.append(pm0); T.append(r["tsi"]); Y.append(y); Mk.append(m)
        meta.append((r["sc"]["id"], r["sc"]["line"], r["sc"]["lam"], r["sc"]["tau"], r["unstable"], r["sc"]["fbus"]))
    meta = np.array(meta, dtype=object)
    return dict(X=np.array(Xs), pm0=np.array(P), tsi=np.array(T), Y=np.array(Y), mask=np.array(Mk),
                id=meta[:, 0].astype(int), line=meta[:, 1].astype(str), lam=meta[:, 2].astype(float),
                tau=meta[:, 3].astype(float), unstable=meta[:, 4].astype(bool), fbus=meta[:, 5].astype(int))
