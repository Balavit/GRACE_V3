"""Re-simulate excluded runs and report why they were excluded (reviewer item M5a / R1-D1a).  Needs ANDES 1.8.7.
usage: python inv_fail.py <system> <family> <n_total> <seed_off> <id> [<id> ...]
       python inv_fail.py ieee39 base 3600 0 17 52 301
For every id the script regenerates the scenario with gen2.scenarios (same seeds), simulates it and prints: power-flow convergence, TDS convergence,
the last simulated time relative to clearing, and the maximum angle separation at the stop.  Our audit of 8 of the 202 excluded 39-bus runs found that
they stop at the clearing instant with 72-183 deg separation or do not converge; the unstable share of the excluded runs is therefore unknown.
"""
import sys, traceback, numpy as np
import gen2

def main(system, family, n_total, seed_off, ids):
    scen = {s["id"]: s for s in gen2.scenarios(system, family, n_total, seed_off)}
    for i in ids:
        sc = scen[i]; print(f"--- id {i}: line {sc['line']} tau {sc['tau']:.3f} lam {sc['lam']:.3f}")
        try: r = gen2.simulate(system, sc)
        except Exception as e: print("   exception:", repr(e)[:200]); traceback.print_exc(limit=2); continue
        if r is None: print("   power flow did not converge"); continue
        tc = r["tc"]; print(f"   TDS converged {r['converged']}  last t - tc = {r['t'][-1] - tc:+.3f} s  stopped {r['stopped']}  max separation {r['dmax']:.1f} deg  unstable {r['unstable']}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), [int(v) for v in sys.argv[5:]])
