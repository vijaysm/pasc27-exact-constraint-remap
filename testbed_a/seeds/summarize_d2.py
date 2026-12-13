import json, glob, numpy as np
runs = {int(f.split("_s")[-1][:-5]): json.load(open(f)) for f in sorted(glob.glob("results_seeds_d2_s*.json"))}
S = sorted(runs); print("seeds", S)
F = ["Y2_2", "Y16_32", "bell", "disk"]
groups = {k: [k] for k in F} | {"random": [f"rand{i}" for i in range(20)]}
summ = {}
for norm in ("L2", "L1"):
    print(norm)
    for g, fl in groups.items():
        v = lambda s, m: np.mean([runs[s]["results"][p][f][m][norm] for p in runs[s]["results"] for f in fl])
        r1 = v(S[0], "R1"); r2c = v(S[0], "R2+CAAS strict")
        row = {"R1": r1, "R2+CAAS strict": r2c}
        txt = f"  {g:7s} R1 {r1:.3e} R2C {r2c:.3e}"
        for m in ("A", "B", "C+CAAS"):
            per = np.array([v(s, m) for s in S]); rel = per / r1 - 1
            row[m] = dict(vals=per.tolist(), rel_mean=rel.mean(), rel_min=rel.min(), rel_max=rel.max())
            txt += f" | {m} {per.mean():.3e} ({100*rel.mean():+.1f}% [{100*rel.min():+.1f},{100*rel.max():+.1f}])"
        summ[f"{norm}|{g}"] = row; print(txt)
ext = max(max(r["results"][p][f][m]["overshoot"] + r["results"][p][f][m]["undershoot"]
              for p in r["results"] for f in r["results"][p] for m in ("A", "B", "C+CAAS")) for r in runs.values())
cons = max(max(r["results"][p][f][m]["cons"] for p in r["results"] for f in r["results"][p] for m in ("A", "B", "C+CAAS")) for r in runs.values())
feas = all(r["results"][p][f]["C_feasible"] for r in runs.values() for p in r["results"] for f in r["results"][p])
minw = min(min(d["minA"], d["minB"]) for r in runs.values() for d in r["diag"].values())
print(f"max extrema A/B/C+CAAS {ext:.1e}, max cons {cons:.1e}, 2C bounds feasible in every case {feas}, min weight A/B {minw:.1e}")
summ["checks"] = dict(max_extrema=ext, max_cons=cons, C_feasible_all=feas, min_weight=minw, seeds=S)
json.dump(summ, open("summary_seeds_d2.json", "w"), indent=1)
