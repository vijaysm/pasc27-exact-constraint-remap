"""Summarize Design 2G runs: unseen Testbed A pairs (mean over 4 pairs, seed mean and range) and the
refinement study (observed orders), with Design 2B from the earlier five seed runs for comparison."""
import json, glob, os, numpy as np
D = os.path.dirname(os.path.abspath(__file__)); E = os.path.join(D, "..", "seeds")
import re
runs = {o: [json.load(open(f)) for f in sorted(glob.glob(f"{D}/results_o{o}_s*.json")) if re.search(r"_s[0-9]+\.json$", f)] for o in (2, 3)}
groups = {"Y2_2": ["Y2_2"], "Y16_32": ["Y16_32"], "bell": ["bell"], "disk": ["disk"], "random": [f"rand{i}" for i in range(20)]}
cls = ["R1", "R2", "R2+CAAS ext"]; lrn = ["G0 prior+exact", "G learned+exact", "G+CAAS"]
out = {"n_seeds": {o: len(v) for o, v in runs.items()}, "test": {}, "conv": {}, "checks": {}}
ref = next(v[0] for v in runs.values() if v)
d2 = json.load(open(f"{E}/summary_seeds_d2.json"))
def tmean(r, m, fl, k="L2"): return float(np.mean([r["test"][p][f][m][k] for p in r["test"] for f in fl]))
for g, fl in groups.items():
    row = {m: tmean(ref, m, fl) for m in cls}
    row["2B (5 seeds, earlier run)"] = float(np.mean(d2[f"L2|{g}"]["B"]["vals"]))
    for o, rs in runs.items():
        for m in lrn:
            v = [tmean(r, m, fl) for r in rs]
            if v: row[f"o{o} {m}"] = dict(mean=float(np.mean(v)), min=float(min(v)), max=float(max(v)))
    out["test"][g] = row
# checks: worst exactness and extrema over all runs, pairs, fields
for o, rs in runs.items():
    for m in lrn:
        if not rs: continue
        out["checks"][f"o{o} {m}"] = dict(
            max_cons=max(r["test"][p][f][m]["cons"] for r in rs for p in r["test"] for f in r["test"][p]),
            max_extrema=max(r["test"][p][f][m]["overshoot"] + r["test"][p][f][m]["undershoot"] for r in rs for p in r["test"] for f in r["test"][p]))
    if rs:
        out["checks"][f"o{o} weights"] = dict(
            min_w=min(r["diag"][p]["G"]["min_w"] for r in rs for p in r["diag"]),
            neg_frac_max=max(r["diag"][p]["G"]["neg_frac"] for r in rs for p in r["diag"]),
            row_resid=max(max(r["diag"][p]["G"]["row_const"], r["diag"][p]["G"]["row_moments"]) for r in rs for p in r["diag"]),
            cons_resid=max(r["diag"][p]["G"]["cons"] for r in rs for p in r["diag"]),
            inner_recall_min=min(r["diag"][p]["recall"][1] for r in rs for p in r["diag"]))
# refinement
conv_old = [json.load(open(f)) for f in sorted(glob.glob(f"{E}/results_conv_s*.json"))]
keys = list(ref["conv"]); h = [ref["conv"][k]["h_s"] for k in keys]
order = lambda e: [float(np.log(e[i] / e[i + 1]) / np.log(h[i] / h[i + 1])) for i in range(len(e) - 1)]
for fn in ("Y2_2", "Y16_32", "bell"):
    res = {}
    for m in cls: e = [ref["conv"][k][fn][m]["L2"] for k in keys]; res[m] = dict(L2=e, order=order(e))
    eb = [float(np.mean([x["L2"] for c in conv_old for x in c if x["field"] == fn and x["method"] == "B learned" and x["ns"] == 6 * ne * ne]))
          for ne in (12, 24, 48)]
    res["2B (earlier run, seed mean)"] = dict(L2=eb, order=order(eb))
    for o, rs in runs.items():
        for m in lrn:
            if not rs: continue
            e = [float(np.mean([r["conv"][k][fn][m]["L2"] for r in rs])) for k in keys]
            res[f"o{o} {m}"] = dict(L2=e, order=order(e))
    out["conv"][fn] = res
json.dump(out, open(f"{D}/summary_design2g.json", "w"), indent=1)
def fmt(v): return f"{v['mean']:.2e} [{v['min']:.2e},{v['max']:.2e}]" if isinstance(v, dict) else f"{v:.2e}"
for g, row in out["test"].items():
    print(f"\n[{g}] L2, mean over 4 unseen pairs"); [print(f"  {m:28s} {fmt(v)}") for m, v in row.items()]
for fn, res in out["conv"].items():
    print(f"\n[refinement {fn}] L2 at h levels; observed orders")
    for m, v in res.items(): print(f"  {m:28s} {' '.join(f'{x:.2e}' for x in v['L2'])}  orders {' '.join(f'{x:.2f}' for x in v['order'])}")
print("\nchecks", json.dumps(out["checks"], indent=1))
