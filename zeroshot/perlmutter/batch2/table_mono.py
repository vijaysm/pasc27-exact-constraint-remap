import json, glob, re, sys, numpy as np
D = sys.argv[1]
rows = ["FV2 unlimited", "FV2+P2", "FV2+P2+CAAS extended", "FV2u+CAAS extended", "D1 learned limiter", "2A", "2B", "2C+CAAS"]
res = {k: {f: {"r": [], "ex": [], "frac": [], "glob": []} for f in ("cap", "land", "Y16_32")} for k in rows}
best = {f: [] for f in ("cap", "land", "Y16_32")}; defect = {f: [] for f in ("cap", "land")}
for fn in sorted(glob.glob(D + "/results_monotone_*.json")):
    r = json.load(open(fn))
    for f in ("cap", "land", "Y16_32"):
        rec = r["fields"][f]; g = {}
        for m, v in rec.items(): g.setdefault(re.sub(r" s\d$", "", m), []).append(v)
        fv2 = g["FV2"][0]["l2"]
        for k in rows:
            vs = g[k]; res[k][f]["r"].append(np.mean([v["l2"] for v in vs]) / fv2)
            res[k][f]["ex"].append(max(v["local_extended_max"] for v in vs)); res[k][f]["frac"].append(max(v["local_extended_frac"] for v in vs))
            res[k][f]["glob"].append(max(v["global"] for v in vs))
        cl = min(np.mean([v["l2"] for v in g[k]]) for k in ["FV2", "FV2 unlimited", "FV2+P2", "FV2+P2+CAAS extended", "FV2u+CAAS extended", "FV2u+CAAS strict"])
        le = min(min(v["l2"] for v in g[k]) for k in ["D1 learned limiter", "2A", "2B", "2C+CAAS"])  # best seed
        lm = min(np.mean([v["l2"] for v in g[k]]) for k in ["D1 learned limiter", "2A", "2B", "2C+CAAS"])  # best seed mean
        bk = min(["FV2", "FV2+P2+CAAS extended"], key=lambda k: g[k][0]["l2"])
        best[f].append((r["pair"], lm / cl - 1, le / cl - 1, bk))
        if f in defect and "defect_merged" in g["FV2+P2+CAAS extended"][0]: defect[f].append(g["FV2+P2+CAAS extended"][0]["defect_merged"])
for k in rows:
    s = " ".join(f"{f}: {min(res[k][f]['r']):.2f}-{max(res[k][f]['r']):.2f} ex {max(res[k][f]['ex']):.2g} frac {max(res[k][f]['frac']):.2f} glob {max(res[k][f]['glob']):.1e} |" for f in ("cap", "land", "Y16_32"))
    print(f"{k:22s} {s}")
for f in best: print(f, "best learned (seed mean) vs best classical:", [(p, round(a, 3), round(b, 3), bk) for p, a, b, bk in best[f]])
print("defect", {f: (min(v), max(v)) for f, v in defect.items()})
