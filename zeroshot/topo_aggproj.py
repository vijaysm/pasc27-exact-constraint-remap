"""Add agglomerated constraint projections (aggproj.py) to a topology pair. Writes results_topology_<pair>_agg.json
with FV2, FV2+P, FV2+P2 (plain) and FV2+P / FV2+P2 with agglomerated constraints for tau in 0.25, 0.5, 1, plus
the Gram matrix extreme eigenvalues of the plain and agglomerated P2 constraint sets."""
import sys, json
from evalcore import *
from aggproj import groups, AggProj, gram_cond_estimate

tag = sys.argv[1]
t0 = time.time()
S, T = pickle.load(open(os.path.join(CACHE, f"meshes_{tag}.pkl"), "rb"))
O, moms = cached_overlaps(tag, S, T)
P = MeshPair(S, T, O, moms)
w = T.area / T.area.sum()
Os = O.tocsr()
dom = np.asarray(Os.argmax(axis=1)).ravel()
ratio = S.area / T.area[dom]
res = {"pair": tag, "n_src": S.n, "n_tgt": T.n,
       "src_to_dominant_tgt_area_ratio": {"min": float(ratio.min()), "p01": float(np.quantile(ratio, 0.01)),
                                          "median": float(np.median(ratio)), "frac_below_1": float((ratio < 1).mean())},
       "taus": {}, "fields": {}}
C1, C2 = P.U.A, P.H.A2m
NOGRAM = os.environ.get("NOGRAM") == "1"   # shift invert eigsh hung on cs64-vor6; skip there
res["gram_P2_plain"] = None if NOGRAM else gram_cond_estimate(C2, T.area)
proj = {}
for tau in (0.25, 0.5, 1.0):
    gid, ng, nsmall = groups(Os, S.area, T.area, tau)
    proj[tau] = (AggProj(C1, S.area, gid, ng, T.area), AggProj(C2, S.area, gid, ng, T.area))
    res["taus"][str(tau)] = {"n_constraints": ng, "n_small": nsmall, "gram_P2": None if NOGRAM else gram_cond_estimate(proj[tau][1].C, T.area)}
    print(f"  tau {tau}: {ng} constraints, {nsmall} small cells, gram {res['taus'][str(tau)]['gram_P2']}", flush=True)
print(f"{tag}: plain P2 gram {res['gram_P2_plain']}, ratio {res['src_to_dominant_tgt_area_ratio']} ({time.time()-t0:.0f}s)", flush=True)
for name, fun in all_fields().items():
    x = an.unstructured_avg(S, fun, refine=2); yt = an.unstructured_avg(T, fun, refine=1)
    z = P.fv2(x)
    out = {"FV1": P.fv1(x), "FV2": z, "FV2+P": P.fv2p(x), "FV2+P2": P.fv2p2(x)}
    for tau, (pa, pa2) in proj.items():
        out[f"FV2+P agg{tau}"] = pa(z, x)
        out[f"FV2+P2 agg{tau}"] = pa2(z, x)
    rec = record(out, yt, P, x, w)
    res["fields"][name] = rec
    print(f"  {name:7s} " + " ".join(f"{k} {rec[k]['l2']:.2e}" for k in out), flush=True)
json.dump(res, open(os.path.join(HERE, f"results_topology_{tag}_agg.json"), "w"), indent=1)
print(f"done {time.time()-t0:.0f}s")
