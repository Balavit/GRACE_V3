"""Check of the line identity inferred for the PowerFactory data set (reviewer items M5b / R1-D5).

pf_adapter.PFCtx infers line = (index // 42) % 34 from the sample order.  If the inference is right, cases that share an inferred line (same loading block, same
clearing time) should have more similar early post-clearing speed-deviation profiles than cases of different lines.  The script computes
  (1) the ratio of the mean distance between cases of DIFFERENT lines to the mean distance between cases of the SAME line, inside cells of equal
      (load block, clearing time, fault position)  [ratio > 1 supports the inference];
  (2) a permutation test: p-value for that ratio when the line labels are shuffled inside each load block;
  (3) the share of 1-nearest-neighbours (same load block and clearing time, other fault position) that carry the same inferred line.
usage: python check_pf_line_id.py [n_perm]     (set GRACE_PF_PATH to tsa_data.pkl of Mendeley Data DOI 10.17632/p992nhb8ss.1)
STATUS: written and tested on synthetic data only; the Mendeley file was not accessible when the revision was prepared (see TODO.md).
"""
import sys, numpy as np

def profile(ctx, W=6):
    X = ctx.DS[W]["X"]; return X[..., 1].reshape(len(X), -1)            # speed-deviation channel of the first W frames

def stat(F, line, cell):
    """ratio of mean between-line distance to mean within-line distance, averaged over cells"""
    num = den = 0.0; cnt_s = cnt_d = 0
    for c in np.unique(cell):
        ix = np.where(cell == c)[0]
        if len(ix) < 4: continue
        D = np.linalg.norm(F[ix][:, None] - F[ix][None], axis=2); same = line[ix][:, None] == line[ix][None]; off = ~np.eye(len(ix), dtype=bool)
        if (same & off).any(): den += D[same & off].sum(); cnt_s += (same & off).sum()
        if (~same).any(): num += D[~same].sum(); cnt_d += (~same).sum()
    return (num / cnt_d) / (den / cnt_s)

def main(ctx, n_perm=200, seed=0):
    F = profile(ctx); line = ctx.line; rs = np.random.RandomState(seed)
    cell = ctx.lam_idx.astype(int) * 1000 + np.round(ctx.tau * 100).astype(int)            # same loading block and clearing time
    r0 = stat(F, line, cell); print("between/within distance ratio:", round(r0, 3))
    perm = []
    for _ in range(n_perm):
        sh = line.copy()
        for b in np.unique(ctx.lam_idx):
            ix = np.where(ctx.lam_idx == b)[0]; sh[ix] = rs.permutation(sh[ix])
        perm.append(stat(F, sh, cell))
    p = (1 + np.sum(np.array(perm) >= r0)) / (1 + n_perm); print("permutation p-value:", round(float(p), 4))
    hit = n = 0
    for c in np.unique(cell):
        ix = np.where(cell == c)[0]
        if len(ix) < 3: continue
        D = np.linalg.norm(F[ix][:, None] - F[ix][None], axis=2) + np.eye(len(ix)) * 1e9; nn = D.argmin(1)
        hit += (line[ix] == line[ix][nn]).sum(); n += len(ix)
    print("share of nearest neighbours with the same inferred line:", round(hit / n, 3), "(chance level about", round(1 / len(set(line)), 3), ")")
    return r0, p, hit / n

if __name__ == "__main__":
    from pf_adapter import PFCtx
    main(PFCtx(), int(sys.argv[1]) if len(sys.argv) > 1 else 200)
