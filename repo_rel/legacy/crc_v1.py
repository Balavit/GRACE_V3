"""Conformal risk control (CRC) for time-adaptive transient stability decisions."""
import numpy as np
from data import WINDOWS
TGRID = np.round(np.concatenate([np.arange(0.0, 12.0, 0.02), np.arange(12.0, 400.0001, 0.25)]), 4)

def decide(Mk, S, th_s, th_u):
    """Mk: (n,K) margins; S: (K,) scales. Returns decision (1 unstable / 0 stable), step index, undecided flag."""
    n, K = Mk.shape
    dec = np.ones(n, int); step = np.full(n, K - 1); und = np.ones(n, bool)
    for k in range(K):
        open_ = und.copy()
        st = open_ & (Mk[:, k] - th_s * S[k] > 0)
        un = open_ & ~st & (Mk[:, k] + th_u * S[k] < 0)
        dec[st] = 0; dec[un] = 1; step[st | un] = k; und[st | un] = False
    return dec, step, und

def crc_threshold(losses_fn, n, alpha, B=1.0):
    """smallest theta on grid with (n/(n+1)) Rhat + B/(n+1) <= alpha; losses non-increasing in theta."""
    for th in TGRID:
        R = losses_fn(th).mean()
        if n / (n + 1) * R + B / (n + 1) <= alpha: return th
    return TGRID[-1]

def calibrate(Mk, S, y, alpha, beta, rs=None):
    """Class-conditional (Mondrian) CRC. theta_u from the stable calibration cases (early-false-alarm bound <= beta);
    theta_s from the unstable calibration cases (false-dismissal rate <= alpha, conditional on instability)."""
    st, un = ~y, y
    def fa(th):
        return (((Mk[st] + th * S) < 0).any(1)).astype(float)
    th_u = crc_threshold(fa, st.sum(), beta)
    def fd(th):
        dec, _, _ = decide(Mk[un], S, th, th_u)
        return (dec == 0).astype(float)
    th_s = crc_threshold(fd, un.sum(), alpha)
    return th_s, th_u

def evaluate(Mk, S, y, th_s, th_u):
    dec, step, und = decide(Mk, S, th_s, th_u)
    t_ms = np.array(WINDOWS)[step] * 10.0
    return dict(fdr=float(((dec == 0) & y).sum() / max(y.sum(), 1)),
                far=float(((dec == 1) & ~y).sum() / max((~y).sum(), 1)),
                t_mean=float(t_ms.mean()), und=float(und.mean()),
                early=float((step == 0).mean()), acc=float((dec == y).mean()))
