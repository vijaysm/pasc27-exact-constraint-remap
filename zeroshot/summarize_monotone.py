"""Summary of results_monotone_*.json: per pair and field, L2 (seed mean for learned maps), global and local
(strict, extended) bound violations (max over seeds), fraction of target cells outside the extended bounds,
and the consistency defect of the projected maps. Writes summary_monotone.json and prints a table."""
import json, glob, os, re, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ["FV1", "FV2", "FV2 unlimited", "FV2+P2", "FV2+P2+CAAS extended", "FV2u+CAAS strict",
        "FV2u+CAAS extended", "D1 learned limiter", "2A", "2B", "2C+CAAS"]
out = {}
for f in sorted(glob.glob(os.path.join(HERE, "results_monotone_*.json"))):
    r = json.load(open(f)); pair = r["pair"]; out[pair] = {}
    for fld, rec in r["fields"].items():
        g = {}
        for m, v in rec.items():
            g.setdefault(re.sub(r" s\d$", "", m), []).append(v)
        row = {}
        for k in KEYS:
            if k not in g: continue
            vs = g[k]
            row[k] = {"l2": float(np.mean([v["l2"] for v in vs])),
                      "l2_range": [float(min(v["l2"] for v in vs)), float(max(v["l2"] for v in vs))],
                      "global": max(v["global"] for v in vs),
                      "local_strict_max": max(v["local_strict_max"] for v in vs),
                      "local_extended_max": max(v["local_extended_max"] for v in vs),
                      "local_extended_frac": max(v["local_extended_frac"] for v in vs),
                      "cons": max(v["cons"] for v in vs)}
            if "defect_merged" in vs[0]:
                row[k]["defect"] = max(v["defect_merged"] for v in vs)
        out[pair][fld] = row
json.dump(out, open(os.path.join(HERE, "summary_monotone.json"), "w"), indent=1)
for pair, fl in out.items():
    print("==", pair)
    for fld, row in fl.items():
        print(f"  {fld}")
        for k, v in row.items():
            d = f" defect {v['defect']:.1e}" if "defect" in v else ""
            print(f"    {k:22s} l2 {v['l2']:.3e} glob {v['global']:.1e} locS {v['local_strict_max']:.1e} "
                  f"locE {v['local_extended_max']:.1e} fracE {v['local_extended_frac']:.3f} cons {v['cons']:.0e}{d}")
