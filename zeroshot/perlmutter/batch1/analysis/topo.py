"""Cell type pairs: compare refined (Perlmutter, batch 1) with the cloud runs, same statistics as the paper."""
import json, os, numpy as np
import os; NEW = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OLD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
PAIRS = [("cs64-ll180", "cs128-ll360"), ("cs64-vor6", "cs128-vor7"), ("ll90-cs64", "ll180s-cs128"), ("ll90-vor6", "ll180s-vor7")]
SM = ["Y22", "hills", "TC2_h", "RH4_h", "vortex"]
def load(d, tag):
    b = json.load(open(f"{d}/results_topology_{tag}.json"))
    c = f"{d}/results_topology_{tag}_candv3.json"
    u = json.load(open(c)) if os.path.exists(c) else b
    a = json.load(open(f"{d}/results_topology_{tag}_agg.json"))
    return b, u, a
gm = lambda v: float(np.exp(np.mean(np.log(v))))
for old, new in PAIRS:
    for d, tag in ((OLD, old), (NEW, new)):
        b, u, a = load(d, tag)
        F = b["fields"]
        r = lambda rec, k: rec[k]["l2"]
        rel = {}
        rel["FV1"] = gm([r(F[f], "FV1") / r(F[f], "FV2") for f in SM])
        rel["P2 plain"] = gm([r(F[f], "FV2+P2") / r(F[f], "FV2") for f in SM])
        rel["P plain"] = gm([r(F[f], "FV2+P") / r(F[f], "FV2") for f in SM])
        rel["P2 merged"] = gm([r(a["fields"][f], "FV2+P2 agg1.0") / r(F[f], "FV2") for f in SM])
        rel["P merged"] = gm([r(a["fields"][f], "FV2+P agg1.0") / r(F[f], "FV2") for f in SM])
        rel["CAAS ext"] = gm([r(F[f], "FV2u+CAAS extended") / r(F[f], "FV2") for f in SM])
        rel["CAAS strict"] = gm([r(F[f], "FV2u+CAAS strict") / r(F[f], "FV2") for f in SM])
        for p, key in (("D1", "D1 learned limiter"), ("2A", "2A"), ("2B", "2B"), ("2C", "2C+CAAS")):
            src = b if p == "D1" else u
            v = [gm([r(src["fields"][f], f"{key} s{s}") / r(F[f], "FV2") for f in SM]) for s in range(5)]
            rel[p] = (np.mean(v), min(v), max(v))
        # per field per seed ratios to FV1 for 2B, 2A, 2C; D1 to FV2
        ratB = [r(u["fields"][f], f"2B s{s}") / r(F[f], "FV1") for f in SM for s in range(5)]
        ratA = [r(u["fields"][f], f"2A s{s}") / r(F[f], "FV1") for f in SM for s in range(5)]
        ratC = [r(u["fields"][f], f"2C+CAAS s{s}") / r(F[f], "FV1") for f in SM for s in range(5)]
        ratD1 = [r(b["fields"][f], f"D1 learned limiter s{s}") / r(F[f], "FV2") for f in SM for s in range(5)]
        ratext = [r(F[f], "FV2u+CAAS extended") / r(F[f], "FV2") for f in SM]
        # any seed of any learned better than best classical (FV2, ext, P2 merged) over all 7 fields
        nbeat = 0; ncomb = 0
        for f in F:
            best = min(r(F[f], "FV2"), r(F[f], "FV2u+CAAS extended"), r(a["fields"][f], "FV2+P2 agg1.0"))
            ncomb += 1
            for s in range(5):
                for k, src in (("D1 learned limiter", b), ("2A", u), ("2B", u), ("2C+CAAS", u)):
                    if r(src["fields"][f], f"{k} s{s}") < best: nbeat += 1
        cons = {k: max(u["fields"][f][f"{k} s{s}"]["cons"] for f in F for s in range(5)) for k in ("2A", "2B", "2C+CAAS")}
        cons["D1"] = max(b["fields"][f][f"D1 learned limiter s{s}"]["cons"] for f in F for s in range(5))
        extr = {k: max(u["fields"][f][f"{k} s{s}"]["extrema"] for f in F for s in range(5)) for k in ("2A", "2B", "2C+CAAS")}
        extr["D1"] = max(b["fields"][f][f"D1 learned limiter s{s}"]["extrema"] for f in F for s in range(5))
        plainmax = max(r(F[f], k) / r(F[f], "FV2") for f in F for k in ("FV2+P", "FV2+P2"))
        plainmin = min(r(F[f], k) / r(F[f], "FV2") for f in F for k in ("FV2+P", "FV2+P2"))
        consplain = max(F[f][k]["cons"] for f in F for k in ("FV2+P", "FV2+P2"))
        consagg = max(a["fields"][f][k]["cons"] for f in F for k in ("FV2+P2 agg1.0", "FV2+P agg1.0"))
        print(f"\n{tag}: n {b['n_src']}->{b['n_tgt']} ratio min {a['src_to_dominant_tgt_area_ratio']['min']:.4f} frac<1 {a['src_to_dominant_tgt_area_ratio']['frac_below_1']:.3f} gram_plain {a.get('gram_P2_plain')} taus {{{', '.join(f'{t}: {v}' for t,v in a['taus'].items())}}}")
        print("  gm rel FV2:", {k: (round(v, 3) if not isinstance(v, tuple) else tuple(round(x, 3) for x in v)) for k, v in rel.items()})
        print(f"  2B/FV1 [{min(ratB):.2f},{max(ratB):.2f}] 2A/FV1 [{min(ratA):.2f},{max(ratA):.2f}] 2C/FV1 [{min(ratC):.2f},{max(ratC):.2f}] D1/FV2 [{min(ratD1):.2f},{max(ratD1):.2f}] ext/FV2 [{min(ratext):.2f},{max(ratext):.2f}]")
        print(f"  learned beat best classical: {nbeat} of {ncomb*20} (pair,field,seed,design) ; plain P,P2 /FV2 [{plainmin:.2g},{plainmax:.2g}] cons plain {consplain:.1e} cons merged {consagg:.1e}")
        print("  cons max", {k: f"{v:.1e}" for k, v in cons.items()}, " extrema max", {k: f"{v:.1e}" for k, v in extr.items()})
        print("  d2 sinkA/B max", max(v["sinkA"] for v in u["d2_diag"].values()), max(v["sinkB"] for v in u["d2_diag"].values()))
