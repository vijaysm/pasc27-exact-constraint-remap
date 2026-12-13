"""Summary of the one operator across cell types experiment (results_topology_*.json and *_agg.json).
Prints per pair and field: FV1, FV2, FV2+P2 (plain and merged constraints, tau=1), CAAS extended, D1 and 2A/2B/2C+CAAS
(mean and range over five seeds), with conservation and bound diagnostics of the learned maps."""
import json, glob, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = ["cs64-ll180", "cs64-vor6", "ll90-cs64", "ll90-vor6"]
def load(tag):
    f = os.path.join(HERE, f"results_topology_{tag}_candv3.json")
    base = json.load(open(os.path.join(HERE, f"results_topology_{tag}.json")))
    cv3 = json.load(open(f)) if os.path.exists(f) else None
    agg = json.load(open(os.path.join(HERE, f"results_topology_{tag}_agg.json")))
    return base, cv3, agg
out = {}
for tag in PAIRS:
    base, cv3, agg = load(tag)
    use = cv3 or base
    print(f"\n{tag}: {base['src']} {base['n_src']} -> {base['tgt']} {base['n_tgt']}"
          f"{' (Design 2 with candidate graph v3)' if cv3 else ''}; src/dominant tgt area ratio min {agg['src_to_dominant_tgt_area_ratio']['min']:.3f}")
    out[tag] = {}
    for f in base["fields"]:
        b, u, a = base["fields"][f], use["fields"][f], agg["fields"][f]
        g = lambda rec, k: rec[k]["l2"]
        s5 = lambda pref, rec: np.array([g(rec, f"{pref} s{s}") for s in range(5)])
        d1, A, B, C = s5("D1 learned limiter", b), s5("2A", u), s5("2B", u), s5("2C+CAAS", u)
        row = dict(FV1=g(b, "FV1"), FV2=g(b, "FV2"), P2=g(b, "FV2+P2"), P2agg=g(a, "FV2+P2 agg1.0"), Pagg=g(a, "FV2+P agg1.0"),
                   ext=g(b, "FV2u+CAAS extended"), strict=g(b, "FV2u+CAAS strict"),
                   D1=[d1.mean(), d1.min(), d1.max()], A=[A.mean(), A.min(), A.max()], B=[B.mean(), B.min(), B.max()], C=[C.mean(), C.min(), C.max()],
                   consB=max(u[f"2B s{s}"]["cons"] for s in range(5)), extrB=max(u[f"2B s{s}"]["extrema"] for s in range(5)),
                   consC=max(u[f"2C+CAAS s{s}"]["cons"] for s in range(5)), extrC=max(u[f"2C+CAAS s{s}"]["extrema"] for s in range(5)))
        out[tag][f] = row
        print(f"  {f:7s} FV1 {row['FV1']:.2e} FV2 {row['FV2']:.2e} P2 {row['P2']:.2e} P2agg {row['P2agg']:.2e} ext {row['ext']:.2e} "
              f"D1 {d1.mean():.2e} 2A {A.mean():.2e} 2B {B.mean():.2e}[{B.min():.1e},{B.max():.1e}] 2C {C.mean():.2e} "
              f"| 2B/FV1 max {B.max()/row['FV1']:.2f} cons {row['consB']:.0e}/{row['consC']:.0e} extr {row['extrB']:.0e}/{row['extrC']:.0e}")
json.dump(out, open(os.path.join(HERE, "summary_topology.json"), "w"), indent=1)
