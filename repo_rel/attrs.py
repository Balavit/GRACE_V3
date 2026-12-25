"""Per-contingency physical attributes derived from the simulated trajectories (used only for post-hoc analysis)."""
import numpy as np
DT = 0.01

def attributes(r):
    """Return dict: dmax, t_loss (s after clearing, nan if stable), crit (tuple of machine indices that separate), n_crit,
    multiswing (separation fell back by >=10 deg before the final divergence), kind label."""
    d = r["delta"].astype(float); M = r["M"]; tc = r["tc"]; t = r["t"]
    sep = np.degrees(d.max(1) - d.min(1)); i0 = int(np.ceil(tc / DT - 1e-6))
    out = dict(dmax=float(sep[i0:].max()) if len(sep) > i0 else float(sep.max()), unstable=bool(r["unstable"]))
    out["t_loss"] = np.nan; out["crit"] = (); out["n_crit"] = 0; out["multiswing"] = False
    if not r["unstable"]: return out
    hit = np.where((sep >= 360.0) & (np.arange(len(sep)) >= i0))[0]
    j = int(hit[0]) if len(hit) else len(sep) - 1
    out["t_loss"] = float(t[j] - tc)
    dc = d[j] - (d[j] * M).sum() / M.sum()
    o = np.argsort(dc); gaps = np.diff(dc[o]); g = int(np.argmax(gaps))
    A, B = tuple(sorted(o[:g + 1])), tuple(sorted(o[g + 1:]))
    crit = A if (len(A) < len(B) or (len(A) == len(B) and M[list(A)].sum() <= M[list(B)].sum())) else B
    out["crit"] = crit; out["n_crit"] = len(crit)
    seg = sep[i0:j + 1]; run = np.maximum.accumulate(seg)
    out["multiswing"] = bool(((run - seg) >= 10.0).any())
    return out

def stable_class(dmax):
    return "marginal (240-360 deg)" if dmax >= 240 else ("moderate (120-240 deg)" if dmax >= 120 else "clearly stable (<120 deg)")
