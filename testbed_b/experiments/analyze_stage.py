"""Pool seeds of a stage and report gains, spread and the preset decision criteria.

Reads results/<stage>/runs/*/eval.json (written by train_gpu.py, collected by hpc/collect_results.sh), groups runs
by configuration (tag without the trailing _s<seed>), and reports per group:
  heat flux gain vs FV2+P and vs FV2+P2 on test and OOD: mean over seeds, seed standard deviation, and a 95% CI from a
  bootstrap over (seed, run) blocks of 8 snapshots; worst seed; unseen analytic ratios learned / FV2+P2 (TC2, RH4),
  with the number of seeds where learned beats FV2+P2.
Criteria fixed before running: in distribution gain >= 20% (lower CI bound), and learned < FV2+P2 on held out analytic
flows. Writes results/<stage>/summary.json and summary.md.
Usage: python experiments/analyze_stage.py results/stage1
"""
import glob, json, os, re, sys, numpy as np

root = sys.argv[1]; G = {}
for f in sorted(glob.glob(os.path.join(root, "runs", "*", "eval.json"))):
    tag = os.path.basename(os.path.dirname(f)); key = re.sub(r"_s\d+$", "", tag)
    G.setdefault(key, []).append(json.load(open(f)))


def pooled(recs, split, ref, fl="shf"):
    """Bootstrap over (seed, run) blocks of the paired per snapshot reduction 1 - learned / ref."""
    blocks = []
    for r in recs:
        E = r["per_snapshot"][split]; a, b = np.array(E[ref][fl]), np.array(E["learned"][fl])
        blocks.append((1 - b / a).reshape(-1, 8))
    seeds = np.array([bl.mean() for bl in blocks]); allb = np.concatenate(blocks); g = np.random.default_rng(0)
    bo = [allb[g.integers(0, len(allb), len(allb))].mean() for _ in range(5000)]
    return {"mean": float(seeds.mean()), "sd_seed": float(seeds.std(ddof=1)) if len(seeds) > 1 else None, "min_seed": float(seeds.min()),
            "ci95": [float(np.percentile(bo, 2.5)), float(np.percentile(bo, 97.5))], "n_seeds": len(seeds)}


out, lines = {}, ["| config | seeds | test gain vs FV2+P | vs FV2+P2 [95% CI] | seed sd | worst seed | OOD vs FV2+P2 | TC2 learned/FV2+P2 | RH4 learned/FV2+P2 | analytic wins |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
for key, recs in sorted(G.items()):
    o = {sp: {"vs_P": pooled(recs, sp, "FV2+P"), "vs_P2": pooled(recs, sp, "FV2+P2")} for sp in recs[0]["per_snapshot"]}
    an = {}
    for st in recs[0].get("analytic", {}):
        ratios = [r["analytic"][st]["learned"]["shf"] / r["analytic"][st]["FV2+P2"]["shf"] for r in recs]
        an[st] = {"ratio_mean": float(np.mean(ratios)), "ratio_min": float(np.min(ratios)), "wins": int(sum(x < 1 for x in ratios))}
    out[key] = {"swe": o, "analytic": an, "train_seconds_mean": float(np.mean([r["meta"].get("train_seconds", np.nan) for r in recs]))}
    t, t2 = o["test"]["vs_P"], o["test"]["vs_P2"]; od = o.get("ood", {}).get("vs_P2")
    sd = f"{100 * t2['sd_seed']:.1f}" if t2["sd_seed"] is not None else "n/a"
    wins = ", ".join(f"{k} {v['wins']}/{len(recs)}" for k, v in an.items())
    ood = f"{100 * od['mean']:.1f}%" if od else "n/a"
    lines.append(f"| {key} | {len(recs)} | {100 * t['mean']:.1f}% | {100 * t2['mean']:.1f}% [{100 * t2['ci95'][0]:.1f}, {100 * t2['ci95'][1]:.1f}] | {sd} | "
                 f"{100 * t2['min_seed']:.1f}% | {ood} | ")
    lines[-1] += f"{an.get('TC2', {}).get('ratio_mean', float('nan')):.2f} | {an.get('RH4', {}).get('ratio_mean', float('nan')):.2f} | {wins} |"
json.dump(out, open(os.path.join(root, "summary.json"), "w"), indent=1)
md = "\n".join(lines) + "\n\nGains are 1 - error(learned)/error(reference) for the heat flux, paired per snapshot; CI by bootstrap over (seed, run) blocks.\n"
open(os.path.join(root, "summary.md"), "w").write(md); print(md)
