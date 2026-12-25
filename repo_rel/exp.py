"""Experiments: splits, model variants, fixed-window metrics, time-adaptive conformal risk control."""
import numpy as np, pickle, time, sys, json
from sklearn.ensemble import HistGradientBoostingClassifier
from data import load_all, build, WINDOWS, H
from model import SwingNet

R = load_all()
M = R[0]["M"]; Sn = R[0]["Sn"]
K_GOV = (1.0 / 2.1) * Sn / (0.05 * 100.0)       # short-term droop gain: (T2/T3) * Sn / (R * Sbase)
ids = np.array([r["sc"]["id"] for r in R]); lines = np.array([r["sc"]["line"] for r in R])
lam = np.array([r["sc"]["lam"] for r in R])
rng = np.random.RandomState(7)

def split_random():
    p = rng.permutation(len(R)); n = len(R)
    return dict(train=ids[p[:int(.6 * n)]], cal=ids[p[int(.6 * n):int(.8 * n)]], test=ids[p[int(.8 * n):]])

def split_lines():
    ul = np.array(sorted(set(lines))); rs = np.random.RandomState(11); p = rs.permutation(len(ul))
    tr_l, other_l = ul[p[:19]], ul[p[19:]]
    tr_ids = ids[np.isin(lines, tr_l)]; rs.shuffle(tr_ids)
    k = int(0.85 * len(tr_ids))
    return dict(train=tr_ids[:k], cal_naive=tr_ids[k:], heldout=ids[np.isin(lines, other_l)],
                train_lines=list(tr_l), heldout_lines=list(other_l))

def split_op():
    tr = ids[lam <= 1.04].copy(); rs = np.random.RandomState(13); rs.shuffle(tr); k = int(0.85 * len(tr))
    return dict(train=tr[:k], cal_naive=tr[k:], cal=ids[(lam > 1.04) & (lam <= 1.10)], test=ids[lam > 1.10])

def subset(D, sel):
    m = np.isin(D["id"], sel)
    return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(D["id"]) else v) for k, v in D.items()}

def feats(D):
    return np.concatenate([D["X"].reshape(len(D["X"]), -1), D["pm0"]], 1)

def train_variant(kind, Dtr, W, seed, iters=800, U=None):
    if kind == "DD":   net = SwingNet(W, H, M, K_GOV, hidden=96, beta_f=0.0, beta_p=0.0, seed=seed)
    elif kind == "MT": net = SwingNet(W, H, M, K_GOV, hidden=96, beta_f=1.0, beta_p=0.0, seed=seed)
    elif kind == "PI": net = SwingNet(W, H, M, K_GOV, hidden=96, beta_f=1.0, beta_p=1.0, seed=seed)
    elif kind == "PI0": net = SwingNet(W, H, M, None, hidden=96, beta_f=1.0, beta_p=1.0, seed=seed)  # no governor term
    return net.fit(Dtr, iters=iters, batch=128, seed=seed, U=U)

def metrics(m, D):
    y = D["unstable"]; yhat = m < 0
    return dict(acc=float((yhat == y).mean()), fdr=float((~yhat & y).sum() / max(y.sum(), 1)),
                far=float((yhat & ~y).sum() / max((~y).sum(), 1)), mae=float(np.abs(m - D["tsi"]).mean()))

if __name__ == "__main__":
    which = sys.argv[1]
    out = {}
    DS = {W: build(R, W) for W in WINDOWS}
    t0 = time.time()
    if which == "S1":
        sp = split_random(); seeds = [0]; kinds = ["DD", "MT", "PI"]
    elif which == "S2":
        sp = split_lines(); seeds = [0, 1, 2]; kinds = ["DD", "MT", "PI"]
    elif which == "S3":
        sp = split_op(); seeds = [0]; kinds = ["DD", "MT", "PI"]
    elif which == "S2U":
        sp = split_lines(); seeds = [0]; kinds = ["PIU"]
    elif which == "S2G":
        sp = split_lines(); seeds = [0]; kinds = ["PI0"]
    elif which in ("S2L", "S2F"):
        sp = split_lines(); seeds = [0]
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    preds = {}
    NOISE = (0.01, 0.01, 0.02)
    DSn = {W: build(R, W, noise=NOISE, rng=np.random.RandomState(99)) for W in WINDOWS} if which == "S2" else None
    if which in ("S2L", "S2F"):
        W = 10; D = DS[W]; Dtr = subset(D, sp["train"])
        if which == "S2L":
            for lp in (0.001, 0.1, 1.0):
                net = SwingNet(W, H, M, K_GOV, hidden=96, beta_f=1.0, beta_p=lp / 0.01, seed=0).fit(Dtr, iters=iters, batch=128, seed=0)
                preds[("PI_lp", lp)] = dict(m=net.predict(D)[0], id=D["id"]); print("lp", lp, flush=True)
        else:
            rs = np.random.RandomState(3); tr = sp["train"].copy(); rs.shuffle(tr)
            for frac in (0.25, 0.5):
                Dsub = subset(D, tr[: int(frac * len(tr))])
                for kind in ("DD", "MT", "PI"):
                    net = train_variant(kind, Dsub, W, 0, iters=iters)
                    preds[(kind, frac)] = dict(m=net.predict(D)[0], id=D["id"]); print(kind, frac, flush=True)
        pickle.dump(dict(split=sp, preds=preds), open(f"res_{which}.pkl", "wb")); sys.exit()
    for W in WINDOWS:
        D = DS[W]; Dtr = subset(D, sp["train"])
        for kind in kinds:
            for s in seeds:
                ts = time.time()
                if kind == "PIU":
                    rs = np.random.RandomState(5); ho = sp["heldout"].copy(); rs.shuffle(ho)
                    pool = ho[: len(ho) // 2]
                    net = SwingNet(W, H, M, K_GOV, hidden=96, beta_f=1.0, beta_p=1.0, seed=s)
                    net.fit(Dtr, iters=iters, batch=128, seed=s, U=subset(D, pool))
                    preds[("pool_ids",)] = pool
                else:
                    net = train_variant(kind, Dtr, W, s, iters=iters)
                ttrain = time.time() - ts
                m, traj = net.predict(D)
                ti = time.time(); net.predict(subset(D, D["id"][:1])); tinf = time.time() - ti
                mres = net.residual(traj[:, :], D["pm0"]) if kind != "DD" else None
                phys = None if mres is None else (float(np.sqrt(np.mean(mres[0] ** 2))), float(np.sqrt(np.mean(mres[1] ** 2))))
                mtr = net.predict(Dtr)[0]; scale = float(np.median(np.abs(mtr - Dtr["tsi"])))
                preds[(kind, W, s)] = dict(m=m, id=D["id"], ttrain=ttrain, tinf=tinf, scale=scale, phys=phys,
                                            traj=traj.astype(np.float32) if (W == 10 and s == 0) else None,
                                            m_noise=(net.predict(DSn[W])[0] if (DSn is not None and s == 0) else None),
                                            true_res=getattr(net, "true_res", None))
                print(which, kind, W, s, round(ttrain, 1), flush=True)
        # gradient-boosting classifier baselines (also biased pair for time-adaptive consistency baseline)
        Xtr = feats(Dtr); ytr = Dtr["unstable"].astype(int)
        for name, cw in (("GB", None), ("GBu", {0: 1, 1: 5}), ("GBs", {0: 5, 1: 1})):
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight=cw, random_state=0)
            ts = time.time(); clf.fit(Xtr, ytr); ttrain = time.time() - ts
            pr = clf.predict_proba(feats(D))[:, 1]
            preds[(name, W, 0)] = dict(p=pr, id=D["id"], ttrain=ttrain)
    pickle.dump(dict(split=sp, preds=preds), open(f"res_{which}.pkl", "wb"))
    print("done", which, time.time() - t0)
