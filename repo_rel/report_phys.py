import pickle, numpy as np
P = pickle.load(open("phys_all.pkl", "rb")); reps = sorted(P["rep"]); kinds = P["kinds"]
def ms(v): v = np.array(v, float); return v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0
print("reps", reps)
print(f"{'kind':10s} acc60        fdr60        acc150       fdr150       mae150        | GRACE fdr   far         t_mean    und  | fcast rB  traj_mse")
for k in kinds:
    R = [P["rep"][r][k] for r in reps if k in P["rep"][r]]
    if not R: continue
    f = lambda i, m: ms([x["fixed"][i][m] for x in R])
    g = lambda m: ms([x["grace"][m].mean() for x in R])
    ph = [x["phys"] for x in R if x["phys"]]
    print(f"{k:10s} " + "  ".join(f"{a:.3f}±{b:.3f}" for a, b in (f(1, "acc"), f(1, "fdr"), f(3, "acc"), f(3, "fdr"), f(3, "mae"))) + " | " +
          "  ".join(f"{a:.3f}±{b:.3f}" for a, b in (g("fdr"), g("far"))) + f"  {g('t_mean')[0]:.1f}  {g('und')[0]:.3f} | " +
          (f"{np.mean([p['rB'] for p in ph]):.3f} {np.mean([p['traj_mse'] for p in ph]):.3f}" if ph else "-") + f"  (n={len(R)})")
