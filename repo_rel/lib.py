"""Shared experiment library for the revised GRACE study."""
import numpy as np, pickle, time, os
from sklearn.ensemble import HistGradientBoostingClassifier
from data import load_all, build, WINDOWS, H, k_gov
from model import SwingNet
import crc

def _sub(D, keep):
    m = np.isin(D["id"], keep)
    return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(D["id"]) else v) for k, v in D.items()}

class Ctx:
    """All contingencies of one data set, windowed at the four decision instants and aligned on a common id list."""
    def __init__(self, dirs, flt=None, gov=False, **bk):
        R = load_all(dirs)
        if flt is not None: R = [r for r in R if flt(r)]
        full = {W: build(R, W, **bk) for W in WINDOWS}
        ID = full[WINDOWS[-1]]["id"]
        self.DS = {W: _sub(full[W], ID) for W in WINDOWS}
        for W in WINDOWS: assert (self.DS[W]["id"] == ID).all()
        byid = {r["sc"]["id"]: r for r in R}
        self.R = [byid[i] for i in ID]
        self.ID = ID; D0 = self.DS[WINDOWS[0]]
        self.y = D0["unstable"]; self.line = D0["line"]; self.lam = D0["lam"]; self.tau = D0["tau"]; self.tsi = D0["tsi"]
        self.n = len(ID); self.ng = len(self.R[0]["M"]); self.M = np.asarray(self.R[0]["M"], float)
        self.Kg = k_gov(self.R[0]) if gov else np.zeros(self.ng)
        sc = [r["sc"] for r in self.R]
        self.rf = np.array([s.get("rf", 0.0) for s in sc]); self.xf = np.array([s.get("xf", 1e-4) for s in sc]); self.preout = np.array([s.get("pre_out") is not None for s in sc])
        self.family = np.array([s.get("family", "base") for s in sc])
        self.lines = np.array(sorted(set(self.line)))

    def idx(self, mask): return np.where(mask)[0]
    def sub(self, W, idx): return _sub(self.DS[W], self.ID[idx])

# -------------------------------------------------------------------------------- predictors
def train_dd(ctx, tr_idx, W, seed, iters=700, hidden=96, kind="DD", C=3):
    D = ctx.sub(W, tr_idx)
    bf, bp = {"DD": (0.0, 0.0), "MT": (1.0, 0.0), "PI": (1.0, 1.0)}[kind]
    net = SwingNet(W, H, ctx.M, ctx.Kg, hidden=hidden, beta_f=bf, beta_p=bp, seed=seed, C=C)
    net.fit(D, iters=iters, batch=128, seed=seed)
    return net

class Nets:
    """One margin network per decision instant plus the training-error scales; can be applied to any Ctx of the same system."""
    def __init__(self, ctx, tr_idx, seed, iters=700, hidden=96, kind="DD", C=3):
        t0 = time.time(); self.nets, self.S = [], []
        for W in WINDOWS:
            net = train_dd(ctx, tr_idx, W, seed, iters, hidden, kind, C)
            Dtr = ctx.sub(W, tr_idx); mtr = net.predict(Dtr)[0]
            self.S.append(max(float(np.median(np.abs(mtr - Dtr["tsi"]))), 1e-4)); self.nets.append(net)
        self.S = np.array(self.S); self.ttrain = time.time() - t0
    def margins(self, ctx, DSx=None):
        return np.stack([net.predict((DSx or ctx.DS)[W])[0] for net, W in zip(self.nets, WINDOWS)], 1)

def dd_margins(ctx, tr_idx, seed, iters=700, hidden=96, kind="DD", C=3, DSx=None):
    """Train one network per decision instant; return margins for ALL cases (n,K), scales (K,), train time."""
    nets = Nets(ctx, tr_idx, seed, iters, hidden, kind, C)
    return nets.margins(ctx, DSx), nets.S, nets.ttrain

def gb_probs(ctx, tr_idx, cw=None, seed=0, iters=300):
    out = []
    for W in WINDOWS:
        F = lambda D: np.concatenate([D["X"][..., :3].reshape(len(D["X"]), -1), D["pm0"]], 1)
        clf = HistGradientBoostingClassifier(max_iter=iters, learning_rate=0.08, class_weight=cw, random_state=seed)
        Dtr = ctx.sub(W, tr_idx)
        clf.fit(F(Dtr), Dtr["unstable"].astype(int))
        out.append(clf.predict_proba(F(ctx.DS[W]))[:, 1])
    return np.stack(out, 1)

def ta_consistency(pu, ps, p, y):
    """Consistency-based time-adaptive rule of [9]: decide when two oppositely biased classifiers agree; last instant: unbiased."""
    n, K = p.shape; dec = np.full(n, -1); step = np.full(n, K - 1)
    for k in range(K):
        o = dec < 0
        au = o & (pu[:, k] > .5) & (ps[:, k] > .5); as_ = o & (pu[:, k] <= .5) & (ps[:, k] <= .5)
        dec[au] = 1; dec[as_] = 0; step[au | as_] = k
    last = dec < 0; dec[last] = (p[last, -1] > .5).astype(int)
    t = np.array(WINDOWS)[step] * 10.0; nu = y.sum(); ns = (~y).sum()
    return dict(fdr=((dec == 0) & y).sum() / max(nu, 1), far=((dec == 1) & ~y).sum() / max(ns, 1), t_mean=t.mean(),
                n_unst=int(nu), miss=int(((dec == 0) & y).sum()), und=0.0, acc=(dec == y).mean())

# -------------------------------------------------------------------------------- splits
def line_partition(ctx, rs, n_tr):
    p = rs.permutation(len(ctx.lines)); return ctx.lines[p[:n_tr]], ctx.lines[p[n_tr:]]

def train_split(ctx, rs, train_lines, frac=0.85):
    ids = ctx.idx(np.isin(ctx.line, train_lines)); ids = rs.permutation(ids); k = int(frac * len(ids))
    return ids[:k], ids[k:]

def evaluate_decision(Mk, S, y, th_s, th_u, **kw): return crc.evaluate(Mk, S, y, th_s, th_u, **kw)

def summarize(list_of_dicts):
    keys = list_of_dicts[0].keys()
    return {k: np.array([d[k] for d in list_of_dicts], float) for k in keys}
