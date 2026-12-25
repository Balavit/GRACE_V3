"""Adapter for the independent PowerFactory data set (Sokolovic, Mendeley Data, DOI 10.17632/p992nhb8ss.1) -> GRACE context.
Sample order (verified: 6 clearing times periodic in the sample index from the time stamps, unstable share monotone in the load block,
per-line profiles correlated 0.92 across load blocks, symmetric fault-position profile):  index = ((load*34 + line)*7 + position)*6 + clearing_time.
Channels: COI-referenced angle [rad], 100*(speed-1) [%], P-P(first sample) [p.u., Sb=100 MW].  Window = first W post-clearing frames (first frame 10 ms after clearing)."""
import pickle, numpy as np
from lib import _sub
from data import WINDOWS, H
import os
PFDIR = os.environ.get("GRACE_PF_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pf", "tsa_data.pkl"))   # Sokolovic data set, Mendeley Data, DOI 10.17632/p992nhb8ss.1
M_IEEE39 = np.array([500, 30.3, 35.8, 28.6, 26.0, 34.8, 26.4, 24.3, 34.5, 500.0])      # inertia constants [s]; only used for the COI reference (any fixed positive weights give a valid reference)

class PFCtx:
    def __init__(self, path=PFDIR):
        data, target = pickle.load(open(path, "rb"))
        A = np.stack([d.values for d in data]).astype(np.float64); n = len(A)
        tc = np.round(np.array([d.index[0] for d in data]) - 0.01, 2)
        P = A[:, :, 0:10] / 100.0; w = A[:, :, 30:40]; ang = A[:, :, 40:50]
        ang = np.degrees(np.unwrap(np.radians(ang), axis=1))                      # angles are wrapped to +-180 deg in the export
        M = M_IEEE39; Mt = M.sum()
        d = np.radians(ang); dc = d - (d * M).sum(2, keepdims=True) / Mt
        X = np.stack([dc, 100 * (w - 1.0), P - P[:, :1, :]], -1).astype(np.float32)   # (n,60,10,3)
        pm0 = P[:, 0, :]
        i = np.arange(n); self.y = (target.values == 0)
        self.lam_idx = i // (34 * 7 * 6); self.line = ((i // 42) % 34).astype(str); self.pos = (i // 6) % 7; self.tau = tc
        self.lam = 0.8 + 0.05 * self.lam_idx
        self.ID = i; self.n = n; self.ng = 10; self.M = M; self.Kg = np.zeros(10)
        self.lines = np.array(sorted(set(self.line))); self.tsi = np.where(self.y, -1.0, 1.0)      # surrogate margin target: +1 stable / -1 unstable
        self.DS = {}
        for W in WINDOWS:
            self.DS[W] = dict(X=X[:, :W], pm0=pm0, tsi=self.tsi, Y=np.zeros((n, H + 1, 10, 3)), mask=np.zeros((n, H + 1)), id=i, line=self.line,
                              lam=self.lam, tau=self.tau, unstable=self.y, fbus=np.zeros(n, int))
        self.rf = np.zeros(n); self.xf = np.full(n, 1e-4); self.preout = np.zeros(n, bool); self.family = np.array(["pf"] * n)
        self.tsi_w = self.tsi
    def idx(self, mask): return np.where(mask)[0]
    def sub(self, W, idx): return _sub(self.DS[W], self.ID[idx])
