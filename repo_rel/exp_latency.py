"""Computation time and scalability of the GRACE online pipeline (Reviewer comment 6).  Run on an otherwise idle machine.
Single thread.  usage: python exp_latency.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys, time, pickle, platform, numpy as np
from lib import *
import crc

def tm(f, n=2000, warm=50):
    for _ in range(warm): f()
    t = np.empty(n)
    for i in range(n):
        a = time.perf_counter(); f(); t[i] = time.perf_counter() - a
    return dict(mean=t.mean() * 1e6, median=np.median(t) * 1e6, p99=np.percentile(t, 99) * 1e6, max=t.max() * 1e6)

class NumpyRunner:
    """Pure-numpy online implementation of one instant: COI transformation + standardisation + MLP + decision."""
    def __init__(self, net, M):
        self.net, self.M = net, np.asarray(M, float)
        self.W1, self.b1 = net.unflat(net.flat)["trunk"][0]; self.W2, self.b2 = net.unflat(net.flat)["trunk"][1]
        self.Wm, self.bm = net.unflat(net.flat)["m"][0]
        self.mu, self.sd, self.pmu, self.psd = net.mu, net.sd, net.pmu, net.psd
    def prep(self, d, w, te, pm0):
        dc = d - (d @ self.M / self.M.sum())[:, None]
        x = np.stack([dc, 100 * w, te - pm0], -1)
        z = ((x - self.mu) / self.sd).ravel()
        return np.concatenate([z, (pm0 - self.pmu) / self.psd])
    def infer(self, xin):
        h = np.tanh(np.tanh(xin @ self.W1 + self.b1) @ self.W2 + self.b2)
        return float(h @ self.Wm[:, 0] + self.bm[0])

def synthetic_net(ng, W, hidden=96, seed=0):
    rs = np.random.RandomState(seed); din = W * 3 * ng + ng
    class N: pass
    n = N(); n.flat = None
    P = dict(trunk=[(rs.randn(din, hidden) / np.sqrt(din), np.zeros(hidden)), (rs.randn(hidden, hidden) / np.sqrt(hidden), np.zeros(hidden))], m=[(rs.randn(hidden, 1) * .1, np.zeros(1))])
    n.unflat = lambda _: P; n.mu = np.zeros((ng, 3)); n.sd = np.ones((ng, 3)); n.pmu = np.zeros(ng); n.psd = np.ones(ng)
    return n

def main():
    out = dict(machine=dict(cpu=platform.processor() or platform.machine(), python=platform.python_version(), numpy=np.__version__, cores_used=1))
    try: out["machine"]["model"] = [l for l in open("/proc/cpuinfo") if "model name" in l][0].split(":")[1].strip()
    except Exception: pass
    # ----- real 39-bus pipeline
    ctx = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < 1200, gov=True)
    rs = np.random.RandomState(1000); trl, unl = line_partition(ctx, rs, 19); tr, _ = train_split(ctx, rs, trl)
    nets = Nets(ctx, tr, seed=0); Mk = nets.margins(ctx)
    j = 5; r = ctx.R[j]; i0 = int(np.ceil(r["tc"] / 0.01 - 1e-6))
    runners = [NumpyRunner(n, ctx.M) for n in nets.nets]
    ths, thu = 1.0, 0.5; S = nets.S
    res = {}
    for k, W in enumerate(WINDOWS):
        d = r["delta"][i0:i0 + W].astype(float); w = r["omega"][i0:i0 + W].astype(float) - 1; te = r["te"][i0:i0 + W].astype(float); pm0 = r["te"][5].astype(float)
        # sanity: numpy runner equals autograd network
        xin = runners[k].prep(d, w, te, pm0); assert abs(runners[k].infer(xin) - Mk[j, k]) < 1e-5 * max(1, abs(Mk[j, k])) + 1e-6, (runners[k].infer(xin), Mk[j, k])
        res[W] = dict(prep=tm(lambda: runners[k].prep(d, w, te, pm0)), infer=tm(lambda: runners[k].infer(xin)),
                      total=tm(lambda: runners[k].infer(runners[k].prep(d, w, te, pm0))))
    m4 = np.array([[runners[k].infer(runners[k].prep(r["delta"][i0:i0 + W].astype(float), r["omega"][i0:i0 + W].astype(float) - 1, r["te"][i0:i0 + W].astype(float), r["te"][5].astype(float))) for k, W in enumerate(WINDOWS)]])
    res["decision_rule"] = tm(lambda: crc.decide(m4, S, ths, thu), n=5000)
    out["ieee39"] = res
    # ----- scalability with the number of machines (same architecture; synthetic data), window of 150 ms
    sc = {}
    for ng in (4, 10, 29, 48, 100, 200, 500, 1000):
        W = 15; net = synthetic_net(ng, W); M = np.ones(ng) * 5; run = NumpyRunner(net, M)
        d = np.random.randn(W, ng); w = np.random.randn(W, ng) * 1e-3; te = np.random.randn(W, ng); pm0 = np.random.randn(ng)
        xin = run.prep(d, w, te, pm0)
        n_par = sum(a.size + b.size for a, b in (net.unflat(None)["trunk"] + net.unflat(None)["m"]))
        sc[ng] = dict(prep=tm(lambda: run.prep(d, w, te, pm0), n=1000), infer=tm(lambda: run.infer(xin), n=1000), n_params=int(n_par), din=int(xin.size), mem_kb=n_par * 8 / 1024)
    out["scaling_infer"] = sc
    # ----- calibration cost
    cal = {}
    for n in (200, 2000, 20000, 200000):
        rs_ = np.random.RandomState(0); Mk_ = rs_.randn(n, 4) * 0.3 + np.where(rs_.rand(n, 1) < .2, -0.1, 0.4); y_ = Mk_[:, -1] < 0.05
        cal[n] = tm(lambda: crc.calibrate(Mk_, np.full(4, 0.01), y_, 0.05, 0.05), n=20, warm=2)
    out["calibration_cost"] = cal
    # ----- training time vs machines (synthetic regression data, 700 Adam iterations, batch 128)
    trn = {}
    for ng in (10, 48, 100, 200):
        W = 15; M = np.ones(ng) * 5; N = 1000; rs_ = np.random.RandomState(0)
        D = dict(X=rs_.randn(N, W, ng, 3), pm0=rs_.randn(N, ng), Y=rs_.randn(N, H + 1, ng, 3), mask=np.ones((N, H + 1)), tsi=rs_.randn(N) * .3)
        net = SwingNet(W, H, M, np.zeros(ng), hidden=96, beta_f=0, beta_p=0, seed=0)
        t0 = time.time(); net.fit(D, iters=700, batch=128, seed=0); trn[ng] = time.time() - t0
    out["train_time_dd"] = trn
    pickle.dump(out, open("latency_results.pkl", "wb"))
    print(out["machine"]); print({k: v for k, v in out["ieee39"].items() if k != "decision_rule"} if False else "")
    for W in WINDOWS: print(W, {k: round(v["mean"], 1) for k, v in out["ieee39"][W].items()}, "p99 total", round(out["ieee39"][W]["total"]["p99"], 1))
    print("decision rule", out["ieee39"]["decision_rule"])
    print("scaling", {k: (round(v["infer"]["mean"], 1), round(v["prep"]["mean"], 1), v["n_params"]) for k, v in sc.items()})
    print("calib", {k: round(v["mean"] / 1e3, 2) for k, v in cal.items()}, "train", trn)

if __name__ == "__main__":
    main()
