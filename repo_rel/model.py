"""Swing-residual multi-task network (SwingNet) implemented with autograd."""
import autograd.numpy as np
from autograd import grad
from autograd.misc import flatten
import numpy as onp
DT, WB = 0.01, 2 * onp.pi * 60

def init(sizes, rs):
    return [(rs.randn(m, n) * onp.sqrt(1.0 / m), onp.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]

def mlp(p, h):
    for W, b in p[:-1]: h = np.tanh(h @ W + b)
    W, b = p[-1]; return h @ W + b

class SwingNet:
    def __init__(self, W, H, M, K=None, hidden=128, beta_f=1.0, beta_p=1.0, seed=0, heads=True, hard=False, lam_traj=1.0, C=3):
        self.W, self.H, self.M = W, H, onp.asarray(M)
        self.ng = len(self.M); self.C = C
        self.K = onp.zeros_like(self.M) if K is None else onp.asarray(K)
        self.bf, self.bp, self.heads, self.hard, self.lt = beta_f, beta_p, heads, hard, lam_traj
        rs = onp.random.RandomState(seed)
        din = W * C * self.ng + self.ng
        self.p = dict(trunk=init([din, hidden, hidden], rs), m=init([hidden, 1], rs),
                      f=init([hidden, H * (self.ng if hard else 3 * self.ng)], rs))
        for k in ("m", "f"):
            self.p[k][-1] = (self.p[k][-1][0] * 0.1, self.p[k][-1][1])

    def _inputs(self, X, pm0):
        Z = (X - self.mu) / self.sd
        return onp.concatenate([Z.reshape(len(X), -1), (pm0 - self.pmu) / self.psd], 1)

    def fit_scalers(self, X, pm0, Y, mask):
        self.mu = X.reshape(-1, self.ng, self.C).mean(0); self.sd = X.reshape(-1, self.ng, self.C).std(0) + 1e-6
        self.pmu, self.psd = pm0.mean(0), pm0.std(0) + 1e-6
        dY = onp.diff(Y, axis=1)                          # step-wise increments, per channel scale
        self.ysd = onp.array([dY[..., c].std() for c in range(3)]) * onp.sqrt(self.H) + 1e-6
        # residual scales from the true trajectories (measures model mismatch as well)
        rA, rB = self.residual_np(Y, pm0)
        m = mask[:, 1:, None] * mask[:, :-1, None]
        self.rAs = onp.sqrt((rA ** 2 * m).sum() / (m.sum() * self.ng)) + 1e-9
        self.rBs = onp.sqrt((rB ** 2 * m).sum() / (m.sum() * self.ng)) + 1e-9
        self.true_res = (self.rAs, self.rBs)

    def forward(self, p, Xin, last):
        h = mlp(p["trunk"], Xin)
        h = np.tanh(h)
        m = mlp(p["m"], h)[:, 0]
        if not self.hard:
            inc = mlp(p["f"], h).reshape(len(Xin), self.H, self.ng, 3) * (self.ysd / onp.sqrt(self.H))
            traj = np.concatenate([last[:, None], last[:, None] + np.cumsum(inc, axis=1)], 1)
            return m, traj
        # physics-structured head: predict speed increments; angle and power follow from the swing equation
        inc = mlp(p["f"], h).reshape(len(Xin), self.H, self.ng) * (self.ysd[1] / onp.sqrt(self.H))
        w = np.concatenate([last[:, None, :, 1], last[:, None, :, 1] + np.cumsum(inc, axis=1)], 1) / 100.0
        wc = w - np.sum(w * self.M, -1, keepdims=True) / self.M.sum()
        dd = DT * WB * 0.5 * (wc[:, 1:] + wc[:, :-1])
        d = np.concatenate([last[:, None, :, 0], last[:, None, :, 0] + np.cumsum(dd, axis=1)], 1)
        pmid = -self.M * (w[:, 1:] - w[:, :-1]) / DT - self.K * 0.5 * (w[:, 1:] + w[:, :-1])
        p_full = np.concatenate([last[:, None, :, 2], pmid], 1)       # index h>=1 holds midpoint power of step h-1->h
        traj = np.stack([d, 100.0 * w, p_full], -1)
        return m, traj

    def residual(self, traj, pm0):
        d, w, dp = traj[..., 0], traj[..., 1] / 100.0, traj[..., 2]
        wcoi = np.sum(w * self.M, -1, keepdims=True) / self.M.sum()
        rA = (d[:, 1:] - d[:, :-1]) / DT - WB * 0.5 * ((w - wcoi)[:, 1:] + (w - wcoi)[:, :-1])
        rB = self.M * (w[:, 1:] - w[:, :-1]) / DT + 0.5 * (dp[:, 1:] + dp[:, :-1]) \
             + self.K * 0.5 * (w[:, 1:] + w[:, :-1])
        return rA, rB

    def residual_np(self, Y, pm0):
        return self.residual(Y, pm0)

    def loss(self, flat, Xin, last, pm0, tsi, Y, mask, Xu=None, lastu=None, pmu=None):
        p = self.unflat(flat)
        if self.bf == 0 and self.bp == 0:                       # data-driven margin regressor: skip forecast head
            m = mlp(p["m"], np.tanh(mlp(p["trunk"], Xin)))[:, 0]
            traj = None
        else:
            m, traj = self.forward(p, Xin, last)
        e = m - tsi
        Lm = np.mean(np.where(np.abs(e) < 0.1, 0.5 * e ** 2, 0.1 * (np.abs(e) - 0.05))) / 0.01
        La = 0.0
        if self.bf > 0:
            Yt = Y
            if self.hard:
                Yt = np.concatenate([Y[..., :2], np.concatenate([Y[:, :1, :, 2:], 0.5 * (Y[:, 1:, :, 2:] + Y[:, :-1, :, 2:])], 1)], -1)
            err = ((traj[:, 1:] - Yt[:, 1:]) / self.ysd) ** 2
            La = La + self.lt * self.bf * np.sum(err * mask[:, 1:, None, None]) / (np.sum(mask[:, 1:]) * 3 * self.ng)
        if self.bp > 0 and not self.hard:
            rA, rB = self.residual(traj, pm0)
            Lp = np.mean((rA / self.rAs) ** 2) + np.mean((rB / self.rBs) ** 2)
            if Xu is not None:
                _, tu = self.forward(p, Xu, lastu)
                rA, rB = self.residual(tu, pmu)
                Lp = 0.5 * Lp + 0.5 * (np.mean((rA / self.rAs) ** 2) + np.mean((rB / self.rBs) ** 2))
            La = La + self.bp * 0.01 * Lp
        l2 = sum(np.sum(W ** 2) for W, _ in p["trunk"]) * 1e-5
        part = getattr(self, "part", None)
        if part == "task": return Lm + l2
        if part == "aux": return La
        return Lm + La + l2

    def fit(self, D, iters=1500, lr=2e-3, U=None, batch=256, seed=0, verbose=False, bp_sched=None, pcgrad=False, init_flat=None):
        self.fit_scalers(D["X"], D["pm0"], D["Y"], D["mask"])
        flat, self.unflat = flatten(self.p)
        Xin = self._inputs(D["X"], D["pm0"]); last = D["Y"][:, 0]
        if U is not None: Xu = self._inputs(U["X"], U["pm0"]); lastu = U["X"][:, -1, :, :3]
        g = grad(self.loss)
        if init_flat is not None: flat = init_flat.copy()
        mm = onp.zeros_like(flat); vv = onp.zeros_like(flat)
        rs = onp.random.RandomState(seed); n = len(Xin)
        for i in range(1, iters + 1):
            b = rs.choice(n, min(batch, n), replace=False)
            args = [Xin[b], last[b], D["pm0"][b], D["tsi"][b], D["Y"][b], D["mask"][b]]
            if U is not None:
                bu = rs.choice(len(Xu), min(batch, len(Xu)), replace=False)
                args += [Xu[bu], lastu[bu], U["pm0"][bu]]
            if bp_sched is not None: self.bp = bp_sched(i)
            if pcgrad:
                self.part = "task"; gt = g(flat, *args); self.part = "aux"; ga = g(flat, *args); self.part = None
                dot = float(gt @ ga)
                if dot < 0: ga = ga - dot / (float(gt @ gt) + 1e-12) * gt
                gi = gt + ga
            else:
                gi = g(flat, *args)
            lr_i = lr * (0.5 * (1 + onp.cos(onp.pi * i / iters)) * 0.95 + 0.05)
            mm = 0.9 * mm + 0.1 * gi; vv = 0.999 * vv + 0.001 * gi ** 2
            flat = flat - lr_i * (mm / (1 - 0.9 ** i)) / (onp.sqrt(vv / (1 - 0.999 ** i)) + 1e-8)
            if verbose and i % 250 == 0: print(i, float(self.loss(flat, *args)))
        self.flat = flat
        return self

    def predict(self, D):
        p = self.unflat(self.flat)
        if self.bf == 0 and self.bp == 0:
            Xin = self._inputs(D["X"], D["pm0"])
            return onp.asarray(mlp(p["m"], onp.tanh(mlp(p["trunk"], Xin)))[:, 0]), None
        m, traj = self.forward(p, self._inputs(D["X"], D["pm0"]), D["X"][:, -1, :, :3])
        return onp.asarray(m), onp.asarray(traj)
