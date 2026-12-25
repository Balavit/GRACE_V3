"""Build windowed datasets from simulation records (any number of generators, optional extra physics channels)."""
import numpy as np, pickle, glob
DT, WB = 0.01, 2 * np.pi * 60
import os
WINDOWS = [int(v) for v in os.environ.get('GRACE_WINDOWS', '3,6,10,15').split(',')]          # samples after clearing: 30, 60, 100, 150 ms
H = 25                            # forecast horizon (samples) = 0.25 s

def load_all(path="sims"):
    recs = []
    for k, d in enumerate([path] if isinstance(path, str) else path):
        for f in sorted(glob.glob(f"{d}/s*.pkl")):
            try:
                r = pickle.load(open(f, "rb"))
            except Exception:
                continue
            if r is None or "error" in r: continue
            r["_src"] = d
            if not isinstance(path, str): r["sc"] = dict(r["sc"], id=r["sc"]["id"] + 1000000 * k)
            recs.append(r)
    return recs

def k_gov(r, T2=1.0, T3=2.1, Rdroop=0.05, Sb=100.0):
    """Short-term governor gain K_i = (T2/T3) Sn/(R Sb) of the IEEE-39 TGOV1 data."""
    return (T2 / T3) * np.asarray(r["Sn"], float) / (Rdroop * Sb)

def corrupt(win, kind, level, rng):
    """Measurement degradation applied to a window (W, ng, 3): noise | dropout | pmu_loss | skew."""
    w = win.copy(); W, ng, _ = w.shape
    if kind == "noise":
        sc = np.array([0.01, 0.01, 0.02]) * level
        w += rng.normal(0, 1, w.shape) * sc
    elif kind == "dropout":                       # lost frames: zero-order hold of the previous frame
        for t in range(1, W):
            lost = rng.rand(ng) < level
            w[t, lost] = w[t - 1, lost]
    elif kind == "pmu_loss":                      # a share of PMUs offline: channels frozen at the first value
        off = rng.rand(ng) < level
        w[:, off] = w[0:1, off]
    elif kind == "skew":                          # time skew of up to `level` frames between PMUs
        sk = rng.randint(0, int(level) + 1, ng)
        sk = np.minimum(sk, W)
        for g in range(ng):
            if sk[g] > 0: w[:, g] = np.concatenate([np.repeat(w[0:1, g], sk[g], 0), w[:W - sk[g], g]], 0)
    return w

def build(recs, W, noise=None, rng=None, corrupt_spec=None, extra=None, gov=True):
    """Return inputs X (N, W, ng, C), Pm0 (N,ng), targets: tsi, y (N,H+1,ng,3), mask (N,H+1), meta.
    extra: None | 'acc_const' | 'acc_gov'  -> append the swing-equation acceleration estimate as 4th channel."""
    Xs, P, T, Y, Mk, meta = [], [], [], [], [], []
    for r in recs:
        M = r["M"]; Mt = M.sum(); ng = len(M)
        d = r["delta"].astype(float); w = r["omega"].astype(float) - 1.0; te = r["te"].astype(float)
        pm0 = te[int(round(0.05 / DT))]               # pre-fault electrical power = Pm estimate (t = 50 ms)
        dc = d - (d * M).sum(1, keepdims=True) / Mt    # COI-referenced angle
        i0 = int(np.ceil(r["tc"] / DT - 1e-6)); n = len(r["t"])
        if i0 + W > n: continue
        x = np.stack([dc, 100 * w, te - pm0], -1)       # (n,ng,3)
        win = x[i0:i0 + W].copy()
        if noise is not None:
            win[..., 0] += rng.normal(0, noise[0], win[..., 0].shape)
            win[..., 1] += rng.normal(0, noise[1], win[..., 1].shape)
            win[..., 2] += rng.normal(0, noise[2], win[..., 2].shape)
        if corrupt_spec is not None:
            win = corrupt(win, corrupt_spec[0], corrupt_spec[1], rng)
        if extra is not None:
            K = k_gov(r) if (extra == "acc_gov") else np.zeros(ng)
            dw = win[..., 1] / 100.0
            acc = -(win[..., 2] + K * dw) / M                      # swing-equation acceleration estimate (p.u./s)
            win = np.concatenate([win, acc[..., None]], -1)
        y = np.zeros((H + 1, ng, 3)); m = np.zeros(H + 1)
        seg = x[i0 + W - 1:i0 + W + H]; y[:len(seg)] = seg; m[:len(seg)] = 1
        Xs.append(win); P.append(pm0); T.append(r["tsi"]); Y.append(y); Mk.append(m)
        sc = r["sc"]
        meta.append((sc["id"], sc["line"], sc["lam"], sc["tau"], r["unstable"], sc["fbus"]))
    meta = np.array(meta, dtype=object)
    return dict(X=np.array(Xs), pm0=np.array(P), tsi=np.array(T), Y=np.array(Y), mask=np.array(Mk),
                id=meta[:, 0].astype(int), line=meta[:, 1].astype(str), lam=meta[:, 2].astype(float),
                tau=meta[:, 3].astype(float), unstable=meta[:, 4].astype(bool), fbus=meta[:, 5].astype(int))
