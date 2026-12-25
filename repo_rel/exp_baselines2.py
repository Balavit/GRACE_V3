"""Two further time-adaptive baselines under identical conditions (reviewer item R1-D2): reimplementations in NumPy / scikit-learn, NOT the original code.
  LSTM-conf  : after Yu et al. [10]: one LSTM reads the frames, outputs a probability of instability at the four decision instants; at each instant the case is alarmed if
               p >= theta, declared stable if p <= 1-theta, otherwise it waits; at 150 ms p >= 0.5 decides.  theta fixed at 0.9, and 'tuned' (smallest FAR with calibration FDR <= alpha).
  Trust-score: after Wang and Wu [12]: gradient-boosting prediction plus a trust score (distance to the nearest training case of the other class / distance to the nearest of the
               predicted class) on the flattened window; a decision is issued when the trust score >= tau, otherwise it waits.  tau fixed at 1.5 and 'tuned' as above.
Same partitions, splits (RandomState(1000+rep)), instants and data as exp_stats.py (Protocol A).  usage: python exp_baselines2.py <reps> <splits>"""
import sys, time, pickle, numpy as np
from lib import *
from sklearn.neighbors import NearestNeighbors
INST = [0, 1, 2, 3]

class LSTM:
    def __init__(self, D, H=48, seed=0):
        r = np.random.RandomState(seed); self.H = H; k = 1 / np.sqrt(H)
        self.W = r.uniform(-k, k, (D + H, 4 * H)); self.b = np.zeros(4 * H); self.b[H:2 * H] = 1.0
        self.v = r.uniform(-k, k, H); self.c0 = 0.0
    def forward(self, X, keep):
        B, T, _ = X.shape; H = self.H; h = np.zeros((B, H)); c = np.zeros((B, H)); cache = []; out = {}
        for t in range(T):
            z = np.concatenate([X[:, t], h], 1) @ self.W + self.b
            i = 1 / (1 + np.exp(-z[:, :H])); f = 1 / (1 + np.exp(-z[:, H:2 * H])); o = 1 / (1 + np.exp(-z[:, 2 * H:3 * H])); g = np.tanh(z[:, 3 * H:])
            cn = f * c + i * g; tc = np.tanh(cn); hn = o * tc
            cache.append((np.concatenate([X[:, t], h], 1), i, f, o, g, c, tc)); h, c = hn, cn
            if t in keep: out[t] = h @ self.v + self.c0
        return out, cache
    def grads(self, xb, yb, keep):
        batch = len(xb); H = self.H
        out, cache = self.forward(xb, keep); dh_ext = {t: (1 / (1 + np.exp(-out[t])) - yb)[:, None] / (batch * len(keep)) for t in keep}
        gW = np.zeros_like(self.W); gb = np.zeros_like(self.b); gv = np.zeros_like(self.v); dh = np.zeros((batch, H)); dc = np.zeros((batch, H))
        hs = [c_[3] * c_[6] for c_ in cache]
        for t in reversed(range(len(cache))):
            xi, i, f, o, g, cp, tc = cache[t]
            if t in keep: gv += hs[t].T @ dh_ext[t][:, 0]; dh = dh + dh_ext[t] * self.v
            do = dh * tc; dcn = dc + dh * o * (1 - tc ** 2)
            di = dcn * g; dg = dcn * i; df = dcn * cp; dc = dcn * f
            dz = np.concatenate([di * i * (1 - i), df * f * (1 - f), do * o * (1 - o), dg * (1 - g ** 2)], 1)
            gW += xi.T @ dz; gb += dz.sum(0); dxh = dz @ self.W.T; dh = dxh[:, -H:]
        return [gW, gb, gv]
    def fit(self, X, y, keep, iters=700, batch=128, lr=3e-3, seed=0):
        r = np.random.RandomState(seed); P = [self.W, self.b, self.v]; m = [np.zeros_like(p) for p in P]; s = [np.zeros_like(p) for p in P]
        for it in range(1, iters + 1):
            ix = r.randint(0, len(X), batch); G = self.grads(X[ix], y[ix], keep); nrm = np.sqrt(sum((g_ ** 2).sum() for g_ in G))
            if nrm > 5: G = [g_ * 5 / nrm for g_ in G]
            for k_, (p, g_) in enumerate(zip(P, G)):
                m[k_] = 0.9 * m[k_] + 0.1 * g_; s[k_] = 0.999 * s[k_] + 0.001 * g_ ** 2
                p -= lr * (m[k_] / (1 - 0.9 ** it)) / (np.sqrt(s[k_] / (1 - 0.999 ** it)) + 1e-8)
    def prob(self, X, keep):
        out, _ = self.forward(X, keep); return np.stack([1 / (1 + np.exp(-out[t])) for t in keep], 1)

def run_rule(alarm, stable, y):
    """alarm, stable: (n,K) booleans (decision at instant k); the last instant decides everything left."""
    n, K = alarm.shape; dec = np.full(n, -1); step = np.full(n, K - 1)
    undec = np.ones(n, bool)
    for k in range(K):
        a = alarm[:, k] & undec; s = stable[:, k] & undec; dec[a] = 1; dec[s] = 0; step[a | s] = k; undec &= ~(a | s)
    last = undec; dec[last] = 1                                         # undecided at the last instant: alarmed (as in GRACE)
    t = np.array([30, 60, 100, 150])[step]
    return dict(fdr=float(((dec == 0) & y).sum() / max(y.sum(), 1)), far=float(((dec == 1) & ~y).sum() / max((~y).sum(), 1)), t_mean=float(t.mean()), und=float(last.mean()))

def tune(score_fn, rule, grid, cal, y, alpha):
    best = None
    for th in grid:
        e = run_rule(*rule(score_fn, th, cal), y[cal])
        if e["fdr"] <= alpha and (best is None or e["far"] < best[0]): best = (e["far"], th)
    return best[1] if best else grid[-1]

def main(reps, K):
    ctx = Ctx(["sims"], flt=lambda r: r["sc"]["id"] < 3600, gov=True); y = ctx.y; res = {}
    def rec(k, d): res.setdefault(k, []).append(d)
    W15 = ctx.DS[15]; Xf = W15["X"][..., :3].reshape(ctx.n, 15, -1); pm0 = W15["pm0"]
    Z = np.concatenate([Xf, np.repeat(pm0[:, None, :], 15, 1)], 2)
    for r in range(reps):
        t0 = time.time(); rs = np.random.RandomState(1000 + r)
        tr_lines, un_lines = line_partition(ctx, rs, 19); tr_idx, _ = train_split(ctx, rs, tr_lines); pool = ctx.idx(np.isin(ctx.line, un_lines))
        # ---- LSTM-conf
        mu, sd = Z[tr_idx].reshape(-1, Z.shape[2]).mean(0), Z[tr_idx].reshape(-1, Z.shape[2]).std(0) + 1e-6; Zs = (Z - mu) / sd
        keep = [2, 5, 9, 14]; net = LSTM(Z.shape[2], seed=r); net.fit(Zs[tr_idx], y[tr_idx].astype(float), keep, seed=r); Pl = net.prob(Zs, keep)
        # ---- trust score
        Ps, TS, Pred = [], [], []
        for W in WINDOWS:
            F = ctx.DS[W]["X"][..., :3].reshape(ctx.n, -1); F = np.concatenate([F, pm0], 1); m_, s_ = F[tr_idx].mean(0), F[tr_idx].std(0) + 1e-6; F = (F - m_) / s_
            p = gb_probs(ctx, tr_idx) if False else None
            from sklearn.ensemble import HistGradientBoostingClassifier as HGB
            clf = HGB(max_iter=300, random_state=r).fit(F[tr_idx], y[tr_idx]); pr = clf.predict_proba(F)[:, 1]
            nn1 = [NearestNeighbors(n_neighbors=1).fit(F[tr_idx][y[tr_idx] == c]) for c in (0, 1)]
            d0 = nn1[0].kneighbors(F)[0][:, 0]; d1 = nn1[1].kneighbors(F)[0][:, 0]
            pred = pr >= 0.5; ts = np.where(pred, d0 / np.maximum(d1, 1e-9), d1 / np.maximum(d0, 1e-9))     # >1: closer to the predicted class
            Pred.append(pred); TS.append(ts)
        Pred = np.stack(Pred, 1); TS = np.stack(TS, 1)
        def lstm_rule(theta, idx): p = Pl[idx]; return (p >= theta), (p <= 1 - theta), idx
        def lstm_args(theta, idx): p = Pl[idx]; al = p >= theta; st = p <= 1 - theta; al[:, -1] = p[:, -1] >= 0.5; st[:, -1] = ~al[:, -1]; return al, st
        def ts_args(tau, idx): d = TS[idx] >= tau; pr = Pred[idx]; al = d & pr; st = d & ~pr; al[:, -1] = Pred[idx][:, -1]; st[:, -1] = ~Pred[idx][:, -1]; return al, st
        for k in range(K):
            pp = rs.permutation(pool); cal, te = pp[:len(pp) // 2], pp[len(pp) // 2:]
            for a in (0.05, 0.10):
                rec(("lstm_fixed", a), run_rule(*lstm_args(0.9, te), y[te]))
                th = min([g for g in (0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999)], key=lambda g: (run_rule(*lstm_args(g, cal), y[cal])["fdr"] > a, run_rule(*lstm_args(g, cal), y[cal])["far"]))
                rec(("lstm_tuned", a), run_rule(*lstm_args(th, te), y[te]))
                rec(("ts_fixed", a), run_rule(*ts_args(1.5, te), y[te]))
                tau = min([g for g in (1.0, 1.25, 1.5, 2, 3, 5, 10, 30)], key=lambda g: (run_rule(*ts_args(g, cal), y[cal])["fdr"] > a, run_rule(*ts_args(g, cal), y[cal])["far"]))
                rec(("ts_tuned", a), run_rule(*ts_args(tau, te), y[te]))
        print("rep", r, round(time.time() - t0), {k: (round(np.mean([e["fdr"] for e in v[-K:]]), 3), round(np.mean([e["far"] for e in v[-K:]]), 3)) for k, v in res.items() if k[1] == 0.05}, flush=True)
        pickle.dump({k: summarize(v) for k, v in res.items()}, open("baselines2_results.pkl", "wb"))
if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]))
