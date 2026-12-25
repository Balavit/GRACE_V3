"""Conformal risk control (CRC) for time-adaptive transient stability decisions -- exact (grid-free) implementation.

Decision rule pi(theta_s, theta_u) on margins Mk (n,K) with scales S (K,):
    at instant k:  stable if Mk - theta_s S_k > 0 ;  else unstable if Mk + theta_u S_k < 0 ;  else wait (last instant: unstable).

Because the loss is monotone, every unstable calibration case j has a *critical value* c_j such that it is
dismissed  iff  theta_s < c_j.  Every stable case has a critical value e_j such that it is alarmed early iff theta_u < e_j.
Calibration is then an order-statistic of the critical values (exactly the CRC threshold, no grid).
"""
import numpy as np
from scipy import stats
from data import WINDOWS

# ----------------------------------------------------------------------------------------- decision rule
def _Sk(S, k): return S[k] if S.ndim == 1 else S[:, k]

def decide(Mk, S, th_s, th_u):
    n, K = Mk.shape
    dec = np.ones(n, int); step = np.full(n, K - 1); und = np.ones(n, bool)
    for k in range(K):
        open_ = und.copy()
        st = open_ & (Mk[:, k] - th_s * _Sk(S, k) > 0)
        un = open_ & ~st & (Mk[:, k] + th_u * _Sk(S, k) < 0)
        dec[st] = 0; dec[un] = 1; step[st | un] = k; und[st | un] = False
    return dec, step, und

def evaluate(Mk, S, y, th_s, th_u, groups=None):
    """th_s may be a scalar or (with `groups`) a dict group -> threshold."""
    if groups is not None and isinstance(th_s, dict):
        ths = np.array([th_s[g] for g in groups])
        K = Mk.shape[1]; dec = np.ones(len(y), int); step = np.full(len(y), K - 1); und = np.ones(len(y), bool)
        for k in range(K):
            o = und.copy(); st = o & (Mk[:, k] - ths * _Sk(S, k) > 0)
            un = o & ~st & (Mk[:, k] + th_u * _Sk(S, k) < 0)
            dec[st] = 0; dec[un] = 1; step[st | un] = k; und[st | un] = False
    else:
        dec, step, und = decide(Mk, S, th_s, th_u)
    t_ms = np.array(WINDOWS)[step] * 10.0
    nu = int(y.sum()); ns = int((~y).sum())
    miss = int(((dec == 0) & y).sum()); fa = int(((dec == 1) & ~y).sum())
    return dict(fdr=miss / max(nu, 1), far=fa / max(ns, 1), t_mean=float(t_mean_(t_ms)), und=float(und.mean()),
                early=float((step == 0).mean()), acc=float((dec == y).mean()), n_unst=nu, n_stab=ns, miss=miss, fa=fa,
                t_unst=float(t_ms[y].mean()) if nu else np.nan, t_stab=float(t_ms[~y].mean()) if ns else np.nan)

def t_mean_(t): return t.mean()

# ----------------------------------------------------------------------------------------- critical values
def crit_dismiss(Mk, S, th_u):
    """c_j: unstable case j is declared stable iff theta_s < c_j  (-inf: never)."""
    n, K = Mk.shape
    a = Mk / S                                         # stable condition holds at k iff theta_s < a_k
    u = (Mk + th_u * S) < 0                            # instability condition at k (independent of theta_s)
    first_u = np.where(u.any(1), u.argmax(1), K)       # first instant where the instability condition holds
    c = np.full(n, -np.inf)
    for k in range(K):
        ok = k < first_u
        c[ok] = np.maximum(c[ok], a[ok, k])
    return c

def crit_alarm(Mk, S):
    """e_j: stable case j meets the instability condition at some instant iff theta_u < e_j."""
    return np.max(-Mk / S, axis=1)

# ----------------------------------------------------------------------------------------- thresholds from critical values
def _inf_if_neg(m): return m < 0

def thr_crc(c, level, B=1.0, n_eff=None):
    """smallest theta>=0 with  (n/(n+1)) Rhat(theta) + B/(n+1) <= level ;  Rhat = mean 1{c_j > theta}."""
    n = len(c) if n_eff is None else n_eff
    m = np.floor(level * (n + 1) / B - 1 + 1e-12)       # allowed number of dismissals
    if m < 0: return np.inf                              # level not certifiable with n cases
    if m >= len(c): return 0.0
    return max(0.0, float(np.sort(c)[::-1][int(m)]))

def thr_emp(c, level):
    """empirical-quantile threshold WITHOUT the finite-sample correction:  Rhat(theta) <= level."""
    n = len(c); m = int(np.floor(level * n + 1e-12))
    if m >= n: return 0.0
    return max(0.0, float(np.sort(c)[::-1][m]))

def kstar_pac(n, alpha, delta):
    """largest k with P(Bin(n,alpha) <= k) <= delta  (reject 'risk > alpha' when at most k dismissals are seen)."""
    k = -1
    while k + 1 <= n and stats.binom.cdf(k + 1, n, alpha) <= delta: k += 1
    return k

def thr_pac(c, alpha, delta=0.1):
    """Learn-then-test / fixed-sequence threshold: with prob >= 1-delta over the calibration set, risk(theta) <= alpha."""
    n = len(c); k = kstar_pac(n, alpha, delta)
    if k < 0: return np.inf
    if k >= n: return 0.0
    return max(0.0, float(np.sort(c)[::-1][k]))

def thr_weighted(c, w, w_test, alpha, B=1.0):
    """weighted CRC under covariate shift: weight of {c_j > theta} plus the test weight <= alpha (sum w + w_test)."""
    budget = alpha * (w.sum() + w_test) - B * w_test
    if budget < 0: return np.inf
    o = np.argsort(-c); cs = np.cumsum(w[o]); idx = np.where(cs > budget + 1e-12)[0]
    if len(idx) == 0: return 0.0
    return max(0.0, float(c[o][idx[0]]))

def thr_cluster(c, groups, alpha, B=1.0):
    """line-level (cluster) CRC: loss of a cluster = share of its unstable cases dismissed; clusters are exchangeable units."""
    ug = np.unique(groups); m = len(ug)
    if alpha * (m + 1) - B < 0: return np.inf
    cand = np.r_[0.0, np.sort(np.unique(c[np.isfinite(c)]))]
    gi = np.searchsorted(ug, groups); cnt = np.bincount(gi, minlength=m).astype(float)
    for th in cand:
        loss = np.bincount(gi, weights=(c > th).astype(float), minlength=m) / cnt
        if (loss.sum() + B) / (m + 1) <= alpha + 1e-12: return float(th)
    return float(cand[-1] + 1.0)

# ----------------------------------------------------------------------------------------- calibration entry points
def calibrate(Mk, S, y, alpha, beta=0.05, mode="crc", delta=0.1, weights=None, w_test=None, groups=None, n_all=None):
    """Class-conditional calibration.  theta_u from the stable cases (early-false-alarm bound <= beta, CRC rule);
    theta_s from the unstable cases with the rule `mode`: crc | emp | pac | marginal | weighted | cluster."""
    st, un = ~y, y
    Ss, Su = (S, S) if S.ndim == 1 else (S[st], S[un])
    th_u = thr_crc(crit_alarm(Mk[st], Ss), beta) if st.sum() else 0.0
    if not np.isfinite(th_u): th_u = 1e6
    c = crit_dismiss(Mk[un], Su, th_u)
    if mode == "crc": th_s = thr_crc(c, alpha)
    elif mode == "emp": th_s = thr_emp(c, alpha)
    elif mode == "pac": th_s = thr_pac(c, alpha, delta)
    elif mode == "marginal": th_s = thr_crc(c, alpha, n_eff=(len(y) if n_all is None else n_all))   # loss over ALL cases
    elif mode == "weighted": th_s = thr_weighted(c, weights[un], w_test, alpha)
    elif mode == "cluster": th_s = thr_cluster(c, groups[un], alpha)
    else: raise ValueError(mode)
    return th_s, th_u

def calibrate_groups(Mk, S, y, groups, alpha, beta=0.05, min_n=0, mode="crc"):
    """Group-conditional (Mondrian) thresholds: one theta_s per group from that group's unstable cases."""
    st, un = ~y, y
    th_u = thr_crc(crit_alarm(Mk[st], S), beta)
    if not np.isfinite(th_u): th_u = 1e6
    out = {}
    c_all = crit_dismiss(Mk, S, th_u)
    for g in np.unique(groups):
        cg = c_all[un & (groups == g)]
        out[g] = (thr_crc(cg, alpha) if mode == "crc" else thr_emp(cg, alpha)) if len(cg) else np.inf
    return out, th_u

# ----------------------------------------------------------------------------------------- legacy grid version (for verification)
TGRID = np.round(np.concatenate([np.arange(0.0, 12.0, 0.02), np.arange(12.0, 400.0001, 0.25)]), 4)
def calibrate_grid(Mk, S, y, alpha, beta):
    def crc_threshold(lf, n, a, B=1.0):
        for th in TGRID:
            if n / (n + 1) * lf(th).mean() + B / (n + 1) <= a: return th
        return TGRID[-1]
    st, un = ~y, y
    th_u = crc_threshold(lambda th: (((Mk[st] + th * S) < 0).any(1)).astype(float), st.sum(), beta)
    th_s = crc_threshold(lambda th: (decide(Mk[un], S, th, th_u)[0] == 0).astype(float), un.sum(), alpha)
    return th_s, th_u

# ----------------------------------------------------------------------------------------- statistics helpers
def clopper_pearson(k, n, conf=0.95):
    if n == 0: return (np.nan, np.nan)
    a = 1 - conf
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)

def cp_upper(k, n, conf=0.95):
    """one-sided upper Clopper-Pearson bound"""
    if n == 0: return np.nan
    return 1.0 if k == n else float(stats.beta.ppf(conf, k + 1, n - k))
