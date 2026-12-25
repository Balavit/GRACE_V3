"""Generic contingency generator (ANDES) for several test systems and for distribution-shift families.

usage: python gen2.py <system> <family> <n_total> <start> <end> <outdir> [seed_offset]
systems : ieee39 | kundur | npcc | wecc
families: base      - training distribution (uniform load/dispatch scaling, bolted 3-ph fault, random clearing time)
          dispatch  - strong re-dispatch of the generators (unit outputs re-drawn within +-50 %, same total)
          topology  - N-1: one randomly chosen line is out of service before the fault
          sevtau    - more severe faults: clearing time longer than in the training range
          weak      - reduced-severity faults (fault reactance 2e-4..1e-2 p.u., longer clearing)
          ops       - operations-like ensemble: area-correlated load, merit-order dispatch, planned outages (25 %),
                      relay-type clearing times (discrete cycles) and mixed fault impedance
"""
import andes, numpy as np, sys, time, os, pickle
andes.config_logger(stream_level=50)
HERE = os.path.dirname(os.path.abspath(__file__))
CASES = dict(ieee39=os.path.join(HERE, "ieee39.json"), kundur="kundur/kundur_full.xlsx",
             npcc="npcc/npcc.xlsx", wecc="wecc/wecc_full.xlsx")
# per-system sampling ranges: (lam_lo, lam_hi, tau_lo, tau_hi)  [tau = fault duration in s]
RANGES = dict(ieee39=(0.80, 1.20, 0.05, 0.35), kundur=(0.80, 1.20, 0.05, 0.35),
              npcc=(0.85, 1.15, 0.03, 0.25), wecc=(0.92, 1.08, 0.03, 0.25))
if os.environ.get("GRACE_TAU"):                      # optional override of the clearing-time range, e.g. GRACE_TAU=npcc:0.20,0.35
    _s, _v = os.environ["GRACE_TAU"].split(":"); _lo, _hi = [float(x) for x in _v.split(",")]; RANGES[_s] = RANGES[_s][:2] + (_lo, _hi)
T_FAULT, DT, POST = 0.1, 0.01, 3.0
GEN_MODELS = ("GENROU", "GENSAL", "GENCLS")

def path(system):
    p = CASES[system]
    return p if os.path.isabs(p) else andes.get_case(p)

def load(system):
    return andes.load(path(system), setup=False, no_output=True, default_config=True)

def _connected(buses, edges):
    adj = {b: set() for b in buses}
    for a, b in edges: adj[a].add(b); adj[b].add(a)
    b0 = next(iter(buses)); seen, st = {b0}, [b0]
    while st:
        u = st.pop()
        for v in adj[u]:
            if v not in seen: seen.add(v); st.append(v)
    return len(seen) == len(buses)

def eligible_lines(system):
    """Non-transformer lines whose outage does not island the network."""
    ss = load(system); L = ss.Line.as_df(); buses = set(int(b) for b in ss.Bus.idx.v)
    edges = [(int(a), int(b)) for a, b in zip(L.bus1, L.bus2)]
    out = []
    for k, row in L.iterrows():
        if row.trans == 1: continue
        if _connected(buses, [e for j, e in enumerate(edges) if j != k]):
            out.append((row.idx, int(row.bus1), int(row.bus2), k))
    return out, edges, buses

def pairs_ok(edges, buses, k1, k2):
    return _connected(buses, [e for j, e in enumerate(edges) if j not in (k1, k2)])

def area_labels(ss, n_area=3):
    """Spectral partition of the bus graph into areas (used for area-correlated loading)."""
    buses = [int(b) for b in ss.Bus.idx.v]; ix = {b: i for i, b in enumerate(buses)}
    A = np.zeros((len(buses),) * 2)
    for a, b in zip(ss.Line.bus1.v, ss.Line.bus2.v): A[ix[int(a)], ix[int(b)]] = A[ix[int(b)], ix[int(a)]] = 1
    Lp = np.diag(A.sum(1)) - A
    w, V = np.linalg.eigh(Lp); F = V[:, 1:n_area]
    from sklearn.cluster import KMeans
    lab = KMeans(n_area, n_init=5, random_state=0).fit_predict(F)
    return {b: int(lab[ix[b]]) for b in buses}

def gen_arrays(ss):
    """Concatenate the synchronous machines in a fixed order -> index arrays into x / y."""
    D, W, TE, TM, M, Sn, bus = [], [], [], [], [], [], []
    for name in GEN_MODELS:
        if name not in ss.models: continue
        g = getattr(ss, name)
        if g.n == 0: continue
        D.append(np.asarray(g.delta.a)); W.append(np.asarray(g.omega.a)); TE.append(np.asarray(g.te.a))
        M.append(np.asarray(g.M.v, float)); Sn.append(np.asarray(g.Sn.v, float)); bus.append(np.asarray(g.bus.v, int))
    return [np.concatenate(a) for a in (D, W, TE, M, Sn, bus)]

def simulate(system, sc):
    ss = load(system); rs = np.random.RandomState(sc["seed"])
    tc = T_FAULT + sc["tau"]
    if sc.get("nofault"): tc = T_FAULT
    else:
        ss.add("Fault", dict(bus=sc["fbus"], tf=T_FAULT, tc=tc, xf=sc.get("xf", 1e-4), rf=sc.get("rf", 0.0)))
        ss.add("Toggle", dict(model="Line", dev=sc["line"], t=tc))
    if sc.get("extra_line") is not None: ss.add("Toggle", dict(model="Line", dev=sc["extra_line"], t=tc))
    for q in sc.get("trip_pq", []): ss.add("Toggle", dict(model="PQ", dev=q, t=tc))
    if sc.get("trip_gen") is not None: ss.add("Toggle", dict(model="GENROU", dev=sc["trip_gen"], t=tc))
    ss.setup()
    if sc.get("pre_out") is not None:
        ss.Line.set(src="u", idx=sc["pre_out"], attr="v", value=0)
    lam = sc["lam"]
    nl = ss.PQ.n
    if sc.get("area_sigma", 0) > 0:
        lab = area_labels(ss); fa = {a: 1 + rs.normal(0, sc["area_sigma"]) for a in set(lab.values())}
        fl = np.array([fa[lab[int(b)]] for b in ss.PQ.bus.v])
    else:
        fl = np.ones(nl)
    ind = sc.get("load_noise", 0.1)
    ss.PQ.p0.v[:] = ss.PQ.p0.v * lam * fl * (1 + rs.uniform(-ind, ind, nl))
    ss.PQ.q0.v[:] = ss.PQ.q0.v * lam * fl * (1 + rs.uniform(-ind, ind, nl))
    p0 = ss.PV.p0.v.copy(); npv = ss.PV.n
    mode = sc.get("dispatch", "scale")
    if mode == "scale":
        ss.PV.p0.v[:] = p0 * lam * (1 + rs.uniform(-0.1, 0.1, npv))
    elif mode == "redispatch":                      # unit outputs re-drawn within +-50 %, total kept
        u = rs.uniform(0.5, 1.5, npv); new = p0 * u; new *= p0.sum() / new.sum()
        ss.PV.p0.v[:] = new * lam
    elif mode == "merit":                           # merit-order dispatch with random marginal costs
        cost = rs.uniform(0, 1, npv); order = np.argsort(cost)
        cap = p0 * 1.5; need = p0.sum() * lam; new = np.zeros(npv)
        for i in order:
            new[i] = min(cap[i], need); need -= new[i]
            if need <= 0: break
        ss.PV.p0.v[:] = new
    ss.PFlow.run()
    if not ss.PFlow.converged: return None
    ss.TDS.config.tf = tc + POST; ss.TDS.config.tstep = DT; ss.TDS.config.no_tqdm = 1
    ss.TDS.config.criteria = 1; ss.TDS.config.ddelta_limit = 540
    ss.TDS.run()
    t = np.asarray(ss.dae.ts.t); X = np.asarray(ss.dae.ts.x); Y = np.asarray(ss.dae.ts.y)
    ia, iw, ie, M, Sn, gbus = gen_arrays(ss)
    grid = np.arange(0, tc + POST + 1e-9, DT); grid = grid[grid <= t[-1] + 1e-9]
    keep = np.r_[np.diff(t) > 1e-9, True]; t, X, Y = t[keep], X[keep], Y[keep]
    def rs_(A): return np.stack([np.interp(grid, t, A[:, j]) for j in range(A.shape[1])], 1).astype(np.float32)
    D, W, TE = rs_(X[:, ia]), rs_(X[:, iw]), rs_(Y[:, ie])
    trip_pos = None
    if sc.get("trip_gen") is not None:                       # a disconnected unit reports its last angle, zero speed deviation and zero power
        trip_pos = list(ss.GENROU.idx.v).index(sc["trip_gen"]); it = int(np.ceil(tc / DT - 1e-6))
        D[it:, trip_pos] = D[it - 1, trip_pos]; W[it:, trip_pos] = W[it - 1, trip_pos]; TE[it:, trip_pos] = 0.0
    live = [j for j in range(D.shape[1]) if j != trip_pos]
    sep = np.degrees(D[:, live].max(1) - D[:, live].min(1))
    post = grid >= tc - 1e-9
    dmax = float(sep[post].max()) if post.any() else float(sep.max())
    stopped = t[-1] < tc + POST - 1e-6
    unstable = (dmax >= 360.0) or stopped
    # time at which the separation first reaches 360 deg (nan if never)
    hit = np.where(sep >= 360.0)[0]
    t_loss = float(grid[hit[0]] - tc) if len(hit) else (float(t[-1] - tc) if stopped else np.nan)
    return dict(sc=sc, system=system, tc=tc, t=grid.astype(np.float32), delta=D, omega=W, te=TE,
                dmax=dmax, tsi=float((360 - dmax) / (360 + dmax)), unstable=bool(unstable), stopped=bool(stopped),
                t_loss=t_loss, M=M, Sn=Sn, gbus=gbus, trip_pos=trip_pos, converged=bool(ss.TDS.converged))

def scenarios(system, family, n_total, seed_off=0):
    lines, edges, buses = eligible_lines(system)
    lo, hi, tlo, thi = RANGES[system]
    FI = {"base": 0, "dispatch": 1, "topology": 2, "sevtau": 3, "weak": 4, "ops": 5, "multiline": 6, "loadtrip": 7, "gentrip": 8, "nofault_gen": 9, "nofault_load": 10, "realistic": 11}[family]
    rng = np.random.RandomState(2026 + 1000 * FI + 7 * seed_off)
    out = []
    ssl = load(system); Lid = list(ssl.Line.idx.v)
    for i in range(n_total):
        ln = lines[rng.randint(len(lines))]
        sc = dict(id=i, seed=10000 + 100000 * FI + 1000000 * seed_off + i,
                  family=family, lam=float(rng.uniform(lo, hi)), line=ln[0], fbus=ln[1 + rng.randint(2)],
                  tau=float(rng.uniform(tlo, thi)), line_pos=ln[3])
        if family == "multiline":
            for _ in range(50):
                cand = lines[rng.randint(len(lines))]
                if cand[3] != ln[3] and pairs_ok(edges, buses, ln[3], cand[3]): sc["extra_line"] = cand[0]; break
        elif family in ("loadtrip", "nofault_load"):
            npq = ssl.PQ.n; sc["trip_pq"] = [ssl.PQ.idx.v[j] for j in rng.choice(npq, 3 if family == "loadtrip" else 6, replace=False)]
            if family == "nofault_load": sc["nofault"] = True
        elif family in ("gentrip", "nofault_gen"):
            gi = list(ssl.GENROU.idx.v); sc["trip_gen"] = gi[rng.randint(len(gi) - 1)]       # never the equivalent unit (last)
            if family == "nofault_gen": sc["nofault"] = True
        if family == "realistic":                                 # R1-D3: primary-protection clearing (3-6 cycles at 60 Hz) with 15% slow/backup clearing (8-18 cycles)
            cyc = rng.choice([3, 4, 5, 6], p=[0.2, 0.3, 0.3, 0.2]) if rng.rand() < 0.85 else rng.choice([8, 10, 12, 15, 18])
            sc["tau"] = float(cyc / 60.0)
        if family == "dispatch": sc["dispatch"] = "redispatch"
        elif family == "sevtau": sc["tau"] = float(rng.uniform(thi, thi + 0.10))
        elif family == "weak":                                   # reduced severity: reactive fault impedance, long clearing
            sc["xf"] = float(10 ** rng.uniform(-3.7, -2.0)); sc["tau"] = float(rng.uniform(0.20, 0.40))
        elif family == "topology" or family == "ops":
            if family == "topology" or rng.rand() < 0.25:
                for _ in range(50):
                    cand = lines[rng.randint(len(lines))]
                    if cand[3] != ln[3] and pairs_ok(edges, buses, ln[3], cand[3]):
                        sc["pre_out"] = cand[0]; break
            if family == "ops":
                sc["area_sigma"] = 0.06; sc["load_noise"] = 0.03; sc["dispatch"] = "merit"
                cyc = rng.choice([3, 4, 5, 6, 8, 10, 12, 15, 18])          # relay-type clearing times
                sc["tau"] = float(cyc / 60.0)
                if rng.rand() < 0.5: sc["xf"] = float(10 ** rng.uniform(-3.7, -2.5))
        out.append(sc)
    return out

if __name__ == "__main__":
    system, family = sys.argv[1], sys.argv[2]
    n_total, start, end, outdir = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    seed_off = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    scen = scenarios(system, family, n_total, seed_off)
    os.makedirs(outdir, exist_ok=True); t0 = time.time()
    for sc in scen[start:end]:
        fn = f"{outdir}/s{sc['id']:05d}.pkl"
        if os.path.exists(fn): continue
        try: r = simulate(system, sc)
        except Exception as e: r = dict(sc=sc, error=str(e))
        pickle.dump(r, open(fn, "wb"))
        if sc["id"] % 20 == 0: print(sc["id"], round(time.time() - t0, 1), flush=True)
