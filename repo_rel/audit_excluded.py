"""Audit of the simulations excluded from the data set (reviewer items M5a / R1-D1 / R1-Q2.3).

Classifies every s*.pkl of the given simulation directories as
  ok         - record with trajectories (used by data.load_all)
  pf_failed  - None record (power flow did not converge before the fault)
  error      - record with an 'error' key (exception during the time-domain simulation)
  no_window  - record with trajectories but fewer than max(WINDOWS) post-clearing samples (stopped before/at clearing)
and reports, per class, the number of runs, the mean clearing time tau, the mean loading lambda, the share of 'stopped' / non-converged runs and
the unstable share where it can be determined (records that kept their trajectories).  For pf_failed and error records the label is NOT known;
the script then prints the bound on the full-population false-dismissal rate under the two extreme policies:
  best case  - every excluded unstable run is alarmed at once (FDR_full = FDR * n_u_in / (n_u_in + n_u_ex))
  worst case - every excluded unstable run is missed        (FDR_full = (FDR * n_u_in + n_u_ex) / (n_u_in + n_u_ex))
for n_u_ex between 0 and the number of excluded runs.
usage: python audit_excluded.py <fdr> <simdir> [<simdir> ...]        e.g.  python audit_excluded.py 0.0465 sims
"""
import sys, glob, collections, numpy as np
from safe_pickle import load
from data import WINDOWS, DT

def main(fdr, dirs):
    cls = collections.defaultdict(list); errs = collections.Counter()
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/s*.pkl")):
            try: r = load(f)
            except Exception: cls["unreadable"].append(None); continue
            if r is None: cls["pf_failed"].append(None); continue
            if "error" in r: cls["error"].append(r["sc"]); errs[r["error"][:80]] += 1; continue
            i0 = int(np.ceil(r["tc"] / DT - 1e-6)); n = len(r["t"])
            cls["no_window" if i0 + max(WINDOWS) > n else "ok"].append(r)
    tot = sum(len(v) for v in cls.values()); print("total runs", tot)
    for k, v in cls.items():
        info = ""
        recs = [x for x in v if isinstance(x, dict)]
        if recs and "tc" in recs[0]:
            info = f"  tau mean {np.mean([x['tc'] - 0.1 for x in recs]):.3f}  unstable share {np.mean([x['unstable'] for x in recs]):.3f}  stopped {np.mean([x.get('stopped', False) for x in recs]):.3f}  non-converged {np.mean([not x.get('converged', True) for x in recs]):.3f}"
        elif recs:
            info = f"  tau mean {np.mean([x['tau'] for x in recs]):.3f}  lambda mean {np.mean([x['lam'] for x in recs]):.3f}"
        print(f"{k:10s} n={len(v):5d} ({100 * len(v) / tot:.1f}%){info}")
    print("most common error strings:", errs.most_common(5))
    ok = cls["ok"]; n_u_in = int(sum(r["unstable"] for r in ok)); n_ex = sum(len(cls[k]) for k in ("pf_failed", "error", "no_window"))
    print(f"\nincluded: {len(ok)} runs, {n_u_in} unstable; excluded: {n_ex}")
    for share in (0.0, 0.25, 0.5, 1.0):
        n_u_ex = share * n_ex
        print(f"  if {100 * share:.0f}% of the excluded runs were unstable ({n_u_ex:.0f}): best case FDR_full = {100 * fdr * n_u_in / (n_u_in + n_u_ex):.2f}%,"
              f" worst case = {100 * (fdr * n_u_in + n_u_ex) / (n_u_in + n_u_ex):.2f}%")

if __name__ == "__main__":
    main(float(sys.argv[1]), sys.argv[2:])
