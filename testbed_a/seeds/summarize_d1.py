import json, numpy as np
res = json.load(open("results_seeds_d1.json"))
F = ["Y2_2", "Y16_32", "bell", "disk"]
groups = {k: [k] for k in F} | {"random": [f"rand{i}" for i in range(20)]}
S = range(5)
out = {}
for norm in ("L1", "L2", "Linf"):
    print(norm)
    for g, fl in groups.items():
        v = lambda m: np.mean([res[p][f][m][norm] for p in res for f in fl])
        ext = v("extended"); per = np.array([v(f"learned_s{s}") for s in S])
        r = per / ext - 1
        out[f"{norm}|{g}"] = dict(R2strict=v("strict"), ext=ext, glob=v("global"), oracle=v("oracle"), learned=per.tolist(),
                                 rel_mean=r.mean(), rel_min=r.min(), rel_max=r.max(), oracle_vs_best_fixed=v("oracle")/min(v("strict"),ext,v("global"))-1)
        print(f"  {g:7s} ext {ext:.3e} learned mean {per.mean():.3e} sd {per.std(ddof=1):.1e} | vs ext {100*r.mean():+.1f}% [{100*r.min():+.1f}, {100*r.max():+.1f}] | oracle vs best fixed {100*out[f'{norm}|{g}']['oracle_vs_best_fixed']:+.1f}%")
json.dump(out, open("summary_seeds_d1.json", "w"), indent=1)
