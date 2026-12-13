"""Experiment E4: monotonicity of the classical, limited and learned maps on rough fields.

Earlier runs recorded only global extrema (target values outside the global source range). This run adds local
bound violations, the composition of the second order projection with CAAS, and a field with real coastlines.

Fields: cap (discontinuous, values 1 and 0.1), Y16_32 (high wavenumber), land (1 on land, 0 on sea, from
global-land-mask 1.0.0 at the quadrature points, so cell averages are land fractions; GLOBE derived coastlines).
Maps: FV1, FV2 (Barth Jespersen), FV2 unlimited, FV2+P2 (merged constraints, tau = 1, which equals plain P2 on
every pair whose source is nowhere finer than the target), FV2+P2 followed by CAAS with extended bounds
(new here), FV2u+CAAS strict and extended, D1 (5 seeds), 2A, 2B, 2C+CAAS (5 seeds). Networks: Testbed A Voronoi
meshes only, no retraining.

Metrics per map: relative L2 error about the mean; global violation (max excess over the global source range, divided by
that range); local violation against the strict bounds (min and max over the overlapping source cells) and the
extended bounds (plus their vertex neighbours): max excess divided by the global range, and the fraction of
target cells whose excess is above 1e-10 of the range; the consistency defect max |C2 y - G x| / range for the
maps that involve the projection.

Usage: D2_CAND=v3 python3 exp_monotone.py <pair>   pair: his2 (Testbed B pair, level 2) or a topology tag
Writes results_monotone_<pair>.json.
"""
import sys, json
from evalcore import *
from aggproj import groups, AggProj

tag = sys.argv[1]
t0 = time.time()
if tag.startswith("his"):
    S, T, O, moms = build_pair(int(tag[3:]))
else:
    S, T = pickle.load(open(os.path.join(CACHE, f"meshes_{tag}.pkl"), "rb"))
    O, moms = cached_overlaps(tag, S, T)
P = MeshPair(S, T, O, moms)
w = T.area / T.area.sum()
Os = O.tocsr()
gid, ng, nsmall = groups(Os, S.area, T.area, 1.0)
proj2 = AggProj(P.H.A2m, S.area, gid, ng, T.area)
gsum = np.asarray(proj2.G.sum(1)).ravel()                       # area of each constraint group
print(f"{tag}: {S.n} -> {T.n}, merged constraints {ng} of {S.n} ({nsmall} small cells), ready {time.time()-t0:.0f}s",
      flush=True)
d1nets, d2nets = load_nets()
if os.environ.get("D2_SEEDS"):                                    # memory: the level 2 pair holds one seed at a time
    d2nets = {k: v for k, v in d2nets.items() if str(k) in os.environ["D2_SEEDS"].split(",")}
cand, d2m = d2_maps(P, d2nets)


def land(lat, lon):
    from global_land_mask import globe
    lo = (np.degrees(lon) + 180.0) % 360.0 - 180.0
    return globe.is_land(np.degrees(lat), lo).astype(float)


funs = field_funs()
fields = {"cap": funs["cap"], "Y16_32": funs["Y16_32"], "land": land}
res = {"pair": tag, "n_src": S.n, "n_tgt": T.n, "merged_constraints": ng, "small_cells": nsmall,
       "global_land_mask_version": __import__("importlib.metadata").metadata.version("global-land-mask"),
       "fields": {}}
for name, fun in fields.items():
    x = an.unstructured_avg(S, fun, refine=2); yt = an.unstructured_avg(T, fun, refine=1)
    mass = float(P.as_ @ x)
    d = prep(P, x)
    rng = x.max() - x.min()
    out = {"FV1": P.fv1(x), "FV2": P.fv2(x), "FV2 unlimited": P.fv2u(x)}
    out["FV2+P2"] = proj2(P.fv2(x), x)
    out["FV2+P2+CAAS extended"] = caas(out["FV2+P2"], d["loE"], d["hiE"], P.at, mass)
    for nm, o in (("FV2u+CAAS strict", 0), ("FV2u+CAAS extended", 1)):
        out[nm] = D1.limited(P, x, d, np.full(T.n, o))
    lo_, _ = learned_outputs(P, x, d, d1nets, cand, d2m, mass)
    out.update(lo_)
    rec = {}
    for m_, y in out.items():
        e = errs(y, yt, w)
        e["global"] = float(max(0.0, y.max() - x.max(), x.min() - y.min()) / rng)
        for b, (lo, hi) in (("strict", (d["lo"], d["hi"])), ("extended", (d["loE"], d["hiE"]))):
            ex = np.maximum(np.maximum(y - hi, lo - y), 0.0) / rng
            e[f"local_{b}_max"] = float(ex.max())
            e[f"local_{b}_frac"] = float((ex > 1e-10).mean())
        e["cons"] = float(abs(P.at @ y - mass) / abs(mass))
        if "P2" in m_:
            e["defect_merged"] = float((np.abs(proj2.C @ y - proj2.G @ x) / gsum).max() / rng)
        rec[m_] = e
    res["fields"][name] = rec
    g = lambda k: rec[k]
    def show(k):
        return f"{k.split(' s')[0] if k[-2:-1] == 's' else k}: l2 {g(k)['l2']:.2e} glob {g(k)['global']:.1e} " \
               f"locE {g(k)['local_extended_max']:.1e}/{g(k)['local_extended_frac']:.3f}"
    print(f"  {name}", flush=True)
    for k in ["FV1", "FV2", "FV2 unlimited", "FV2+P2", "FV2+P2+CAAS extended", "FV2u+CAAS extended",
              "D1 learned limiter s0", "2A s0", "2B s0", "2C+CAAS s0"]:
        if k in rec:
            print("    " + show(k), flush=True)
json.dump(res, open(os.path.join(HERE, f"results_monotone_{tag}{os.environ.get('OUT_SUFFIX', '')}.json"), "w"),
          indent=1)
print(f"done {time.time()-t0:.0f}s")
