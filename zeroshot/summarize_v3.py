"""Summaries of results_his_L*.json: reproduction check against testbed_b/experiments/results_refine_classical.json,
errors and seed ranges per method, ratios to FV2+P2, wins, and observed orders between levels.
Writes summary_v3.json and prints the tables used in the manuscript."""
import json, glob, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = {}
for f in sorted(glob.glob(os.path.join(HERE, "results_his_L?.json"))):
    d = json.load(open(f)); R[d["level"]] = d
his = json.load(open(os.path.join(HERE, "..", "testbed_b", "experiments", "results_refine_classical.json")))["unstructured"]
levels = sorted(R)
fields = list(R[levels[0]]["fields"])
out = {"levels": levels, "repro": {}, "table": {}, "orders": {}, "wins": {}}

# 1. reproduction of the Testbed B classical numbers
maxrel = 0.0
for k in levels:
    for fn in fields:
        for m in ("FV1", "FV2", "FV2+P", "FV2+P2"):
            mine = R[k]["fields"][fn][m]["l2"]
            if fn.endswith("_h"):
                theirs = his[str(k)]["states"][fn[:3]][m]["h"]
            else:
                theirs = his[str(k)]["scalars"][fn][m]["l2"]
            rel = abs(mine - theirs) / theirs
            maxrel = max(maxrel, rel)
            out["repro"][f"L{k} {fn} {m}"] = [mine, theirs, rel]
print(f"reproduction of the archived FV1, FV2, FV2+P, FV2+P2 errors: max relative difference {maxrel:.2e}")


def seeds(rec, prefix):
    v = [rec[k]["l2"] for k in rec if k.startswith(prefix) and k[len(prefix):].strip().startswith("s")]
    return v


groups = {"FV1": "FV1", "FV2 (BJ)": "FV2", "FV2 unlimited": "FV2 unlimited", "FV2+P": "FV2+P", "FV2+P2": "FV2+P2",
          "CAAS strict": "FV2u+CAAS strict", "CAAS extended": "FV2u+CAAS extended", "oracle limiter": "FV2u+oracle limiter"}
learned = {"D1 learned limiter": "D1 learned limiter", "2A": "2A", "2B": "2B", "2C+CAAS": "2C+CAAS"}
for k in levels:
    for fn in fields:
        rec = R[k]["fields"][fn]; ref = rec["FV2+P2"]["l2"]; row = {}
        for g, m in groups.items():
            row[g] = {"l2": rec[m]["l2"], "ratio": rec[m]["l2"] / ref}
        for g, p in learned.items():
            v = seeds(rec, p)
            if v:
                v = np.array(v)
                row[g] = {"l2": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "ratio": float(v.mean() / ref),
                          "wins_vs_FV2+P2": int(np.sum(v < ref)), "wins_vs_FV2": int(np.sum(v < rec["FV2"]["l2"])),
                          "n": len(v),
                          "max_extrema": max(rec[f"{p} s{s}"]["extrema"] for s in range(len(v))),
                          "max_cons": max(rec[f"{p} s{s}"]["cons"] for s in range(len(v)))}
        out["table"][f"L{k} {fn}"] = row

# observed orders: h ~ n_tgt^(-1/2)
for i in range(len(levels) - 1):
    k0, k1 = levels[i], levels[i + 1]
    hr = np.sqrt(R[k1]["n_tgt"] / R[k0]["n_tgt"])
    for fn in fields:
        for g in list(groups) + list(learned):
            a = out["table"][f"L{k0} {fn}"].get(g); b = out["table"][f"L{k1} {fn}"].get(g)
            if a and b:
                out["orders"][f"L{k0}-L{k1} {fn} {g}"] = float(np.log(a["l2"] / b["l2"]) / np.log(hr))
json.dump(out, open(os.path.join(HERE, "summary_v3.json"), "w"), indent=1)

for fn in fields:
    print(f"\n[{fn}]  relative L2 about the mean (Testbed B metric); learned: five seed mean [min, max], wins vs FV2+P2")
    for g in list(groups) + list(learned):
        line = f"  {g:18s}"
        for k in levels:
            r = out["table"][f"L{k} {fn}"].get(g)
            if not r:
                line += " " * 34; continue
            if "min" in r:
                line += f" L{k} {r['l2']:.2e} [{r['min']:.2e},{r['max']:.2e}] w{r['wins_vs_FV2+P2']}"
            else:
                line += f" L{k} {r['l2']:.2e} ({r['ratio']:.2f}x)          "
        o = [out["orders"].get(f"L{levels[i]}-L{levels[i+1]} {fn} {g}") for i in range(len(levels) - 1)]
        line += "  orders " + ", ".join("-" if v is None else f"{v:.2f}" for v in o)
        print(line)
