import numpy as np, pickle, json
from data import load_all, build, WINDOWS
from crc import calibrate, evaluate, decide
import exp
R = exp.R
DS_full = {W: build(R, W) for W in WINDOWS}
ID = DS_full[WINDOWS[-1]]["id"]
def _sub(D, keep):
    m = np.isin(D["id"], keep)
    return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(D["id"]) else v) for k, v in D.items()}
DS = {W: _sub(DS_full[W], ID) for W in WINDOWS}
for W in WINDOWS: assert (DS[W]["id"] == ID).all()
def align(pred, key="m"):
    v = pred[key]; idx = {i: j for j, i in enumerate(pred["id"])}
    return np.array([v[idx[i]] for i in ID])
y_all = DS[WINDOWS[0]]["unstable"]; tsi_all = DS[WINDOWS[0]]["tsi"]
line_all = DS[WINDOWS[0]]["line"]
OUT = {}

def margins(res, kind, seed=0):
    Mk = np.stack([align(res["preds"][(kind, W, seed)]) for W in WINDOWS], 1)
    S = np.array([res["preds"][(kind, W, seed)]["scale"] for W in WINDOWS])
    return Mk, S

def gb_margins(res, name="GB"):
    Mk = np.stack([0.5 - align(res["preds"][(name, W, 0)], "p") for W in WINDOWS], 1)
    return Mk

def sel(ids_): return np.isin(ID, ids_)

def fixed_metrics(m, mask):
    y = y_all[mask]; yh = m[mask] < 0
    return dict(acc=(yh == y).mean(), fdr=(~yh & y).sum() / max(y.sum(), 1), far=(yh & ~y).sum() / max((~y).sum(), 1),
                mae=np.abs(m[mask] - tsi_all[mask]).mean())

def ta_consistency(res, mask):
    pu = np.stack([align(res["preds"][("GBu", W, 0)], "p") for W in WINDOWS], 1)[mask]
    ps = np.stack([align(res["preds"][("GBs", W, 0)], "p") for W in WINDOWS], 1)[mask]
    p = np.stack([align(res["preds"][("GB", W, 0)], "p") for W in WINDOWS], 1)[mask]
    n = mask.sum(); dec = np.full(n, -1); step = np.full(n, len(WINDOWS) - 1)
    for k in range(len(WINDOWS)):
        o = dec < 0
        a_u = o & (pu[:, k] > .5) & (ps[:, k] > .5); a_s = o & (pu[:, k] <= .5) & (ps[:, k] <= .5)
        dec[a_u] = 1; dec[a_s] = 0; step[a_u | a_s] = k
    last = dec < 0; dec[last] = (p[last, -1] > .5).astype(int)
    y = y_all[mask]
    return dict(fdr=((dec == 0) & y).sum() / max(y.sum(), 1), far=((dec == 1) & ~y).sum() / max((~y).sum(), 1),
                t_mean=(np.array(WINDOWS)[step] * 10.0).mean(), acc=(dec == y).mean())

def resplit_eval(Mk, S, cal_pool_fn, alpha, beta=0.05, n_rep=200, seed=0):
    rs = np.random.RandomState(seed); outs = []
    for r in range(n_rep):
        cal, test = cal_pool_fn(rs)
        ths, thu = calibrate(Mk[cal], S, y_all[cal], alpha, beta, rs)
        outs.append(evaluate(Mk[test], S, y_all[test], ths, thu))
    keys = outs[0].keys()
    return {k: (float(np.mean([o[k] for o in outs])), float(np.std([o[k] for o in outs]))) for k in keys} | \
           dict(viol=float(np.mean([o["fdr"] > alpha for o in outs])), fdr_all=[o["fdr"] for o in outs])
