"""Experiment E2: one learned operator across source and target cell types.

The Design 1 and Design 2 networks trained only on the Voronoi meshes of Testbed A are applied, with no
retraining, to coarse to fine pairs whose cells are native quadrilaterals (cubed sphere), native latitude
longitude cells (with polar triangles) and icosahedral Voronoi polygons, with exact overlaps. Same fields,
metric and classical baselines as Testbed B (FV1, FV2 with Barth Jespersen limiter, FV2+P, FV2+P2) plus
CAAS on the unlimited FV2 map with strict and extended bounds.

Usage: python3 exp_topology.py <pair>   pair in: cs64-ll180, cs64-vor6, ll90-cs64, ll90-vor6
Writes results_topology_<pair>.json.
"""
import sys, json
from evalcore import *

MESHES = {"cs64": lambda: cubed_sphere(64), "ll180": lambda: latlon_mesh(180, 360, offset=1 / 3),
          "ll90": lambda: latlon_mesh(90, 180), "vor6": lambda: voronoi_mesh(6),
          # finer pairs (Perlmutter runs): every mesh refined once
          "cs128": lambda: cubed_sphere(128), "ll360": lambda: latlon_mesh(360, 720, offset=1 / 3),
          "ll180s": lambda: latlon_mesh(180, 360), "vor7": lambda: voronoi_mesh(7)}
tag = sys.argv[1]
a, b = tag.split("-")
t0 = time.time()
cf = os.path.join(CACHE, f"meshes_{tag}.pkl")
if os.path.exists(cf):
    S, T = pickle.load(open(cf, "rb"))
else:
    S, T = MESHES[a](), MESHES[b]()
    os.makedirs(CACHE, exist_ok=True); pickle.dump((S, T), open(cf, "wb"))
O, moms = cached_overlaps(tag, S, T)
P = MeshPair(S, T, O, moms)
cover_t = np.asarray(O.sum(0)).ravel() / T.area; cover_s = np.asarray(O.sum(1)).ravel() / S.area
print(f"{tag}: {S.name} {S.n} -> {T.name} {T.n}, overlaps {O.nnz}, coverage error "
      f"{max(abs(cover_t - 1).max(), abs(cover_s - 1).max()):.1e}, ready {time.time()-t0:.0f}s", flush=True)
w = T.area / T.area.sum()
d1nets, d2nets = load_nets()
cand, d2m = d2_maps(P, d2nets)
res = {"pair": tag, "src": S.name, "tgt": T.name, "n_src": S.n, "n_tgt": T.n,
       "d2_diag": {s: m["diag"] for s, m in d2m.items()}, "fields": {}}
for name, fun in all_fields().items():
    x = an.unstructured_avg(S, fun, refine=2); yt = an.unstructured_avg(T, fun, refine=1)
    mass = float(P.as_ @ x)
    out = {"FV1": P.fv1(x), "FV2": P.fv2(x), "FV2 unlimited": P.fv2u(x), "FV2+P": P.fv2p(x), "FV2+P2": P.fv2p2(x)}
    d = prep(P, x)
    for nm, o in (("FV2u+CAAS strict", 0), ("FV2u+CAAS extended", 1)):
        out[nm] = D1.limited(P, x, d, np.full(T.n, o))
    lo, flag = learned_outputs(P, x, d, d1nets, cand, d2m, mass)
    out.update(lo)
    rec = record(out, yt, P, x, w)
    rec["flagged_fraction"] = float(flag.mean())
    res["fields"][name] = rec
    g = lambda k: rec[k]["l2"]
    print(f"  {name:7s} FV1 {g('FV1'):.2e} FV2 {g('FV2'):.2e} FV2+P2 {g('FV2+P2'):.2e} ext {g('FV2u+CAAS extended'):.2e} "
          f"D1 {np.mean([g(f'D1 learned limiter s{s}') for s in d1nets]):.2e} "
          f"2B {np.mean([g(f'2B s{s}') for s in d2m]):.2e} ({time.time()-t0:.0f}s)", flush=True)
json.dump(res, open(os.path.join(HERE, f"results_topology_{tag}{os.environ.get('OUT_SUFFIX', '')}.json"), "w"), indent=1)
print(f"done {time.time()-t0:.0f}s")
