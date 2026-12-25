"""Scenario generation: IEEE 39-bus, three-phase line faults cleared by line tripping (ANDES)."""
import andes, numpy as np, sys, time, os, pickle
andes.config_logger(stream_level=50)
import os
CASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ieee39.json')
T_FAULT, DT, POST = 0.1, 0.01, 3.0

def eligible_lines():
    ss = andes.load(CASE, setup=False, no_output=True, default_config=True)
    L = ss.Line.as_df()
    lines = []
    edges = [(int(a), int(b)) for a, b in zip(L.bus1, L.bus2)]
    buses = set(int(b) for b in ss.Bus.idx.v)
    for k, row in L.iterrows():
        if row.trans == 1: continue
        rest = [e for j, e in enumerate(edges) if j != k]
        adj = {b: set() for b in buses}
        for a, b in rest: adj[a].add(b); adj[b].add(a)
        seen, st = {1}, [1]
        while st:
            u = st.pop()
            for v in adj[u]:
                if v not in seen: seen.add(v); st.append(v)
        if len(seen) == len(buses): lines.append((row.idx, int(row.bus1), int(row.bus2)))
    return lines

def simulate(sc):
    ss = andes.load(CASE, setup=False, no_output=True, default_config=True)
    rs = np.random.RandomState(sc["seed"])
    lam = sc["lam"]
    tc = T_FAULT + sc["tau"]
    ss.add('Fault', dict(bus=sc["fbus"], tf=T_FAULT, tc=tc, xf=1e-4, rf=0.0))
    ss.add('Toggle', dict(model='Line', dev=sc["line"], t=tc))
    ss.setup()
    ss.PQ.p0.v[:] = ss.PQ.p0.v * lam * (1 + rs.uniform(-0.1, 0.1, ss.PQ.n))
    ss.PQ.q0.v[:] = ss.PQ.q0.v * lam * (1 + rs.uniform(-0.1, 0.1, ss.PQ.n))
    ss.PV.p0.v[:] = ss.PV.p0.v * lam * (1 + rs.uniform(-0.1, 0.1, ss.PV.n))
    ss.PFlow.run()
    if not ss.PFlow.converged: return None
    ss.TDS.config.tf = tc + POST; ss.TDS.config.tstep = DT; ss.TDS.config.no_tqdm = 1
    ss.TDS.config.criteria = 1; ss.TDS.config.ddelta_limit = 540
    ss.TDS.run()
    t = np.asarray(ss.dae.ts.t)
    g = ss.GENROU
    X = np.asarray(ss.dae.ts.x); Y = np.asarray(ss.dae.ts.y)
    d, w = X[:, g.delta.a], X[:, g.omega.a]
    te, tm = Y[:, g.te.a], Y[:, g.tm.a]
    grid = np.arange(0, tc + POST + 1e-9, DT)
    grid = grid[grid <= t[-1] + 1e-9]
    # remove duplicate event instants (keep post-event value), then linear interpolation onto the grid
    keep = np.r_[np.diff(t) > 1e-9, True]
    t, X, Y = t[keep], X[keep], Y[keep]
    d, w = X[:, g.delta.a], X[:, g.omega.a]
    te, tm = Y[:, g.te.a], Y[:, g.tm.a]
    def rs_(A):
        return np.stack([np.interp(grid, t, A[:, j]) for j in range(A.shape[1])], 1).astype(np.float32)
    D, W, TE, TM = rs_(d), rs_(w), rs_(te), rs_(tm)
    M = np.asarray(g.M.v, dtype=float)
    dcoi = (D * M).sum(1, keepdims=True) / M.sum()
    sep = np.degrees(np.max(D, 1) - np.min(D, 1))
    dmax = float(sep[grid >= tc - 1e-9].max()) if (grid >= tc - 1e-9).any() else float(sep.max())
    stopped = t[-1] < tc + POST - 1e-6
    unstable = (dmax >= 360.0) or stopped
    tsi = (360 - dmax) / (360 + dmax)
    return dict(sc=sc, tc=tc, t=grid.astype(np.float32), delta=D, omega=W, te=TE, tm=TM,
                dmax=dmax, tsi=float(tsi), unstable=bool(unstable), stopped=bool(stopped),
                converged=bool(ss.TDS.converged), M=M, Sn=np.asarray(g.Sn.v, float))

if __name__ == "__main__":
    n_total, start = int(sys.argv[1]), int(sys.argv[2])
    end = int(sys.argv[3]) if len(sys.argv) > 3 else n_total
    lines = eligible_lines()
    rng = np.random.RandomState(2026)
    scen = []
    for i in range(n_total):
        ln = lines[rng.randint(len(lines))]
        scen.append(dict(id=i, seed=10000 + i, lam=float(rng.uniform(0.80, 1.20)), line=ln[0],
                         fbus=ln[1 + rng.randint(2)], tau=float(rng.uniform(0.05, 0.35))))
    os.makedirs("sims", exist_ok=True)
    t0 = time.time()
    for sc in scen[start:end]:
        fn = f"sims/s{sc['id']:05d}.pkl"
        if os.path.exists(fn): continue
        try:
            r = simulate(sc)
        except Exception as e:
            r = dict(sc=sc, error=str(e))
        pickle.dump(r, open(fn, "wb"))
        if sc["id"] % 25 == 0:
            print(sc["id"], round(time.time() - t0, 1), flush=True)
