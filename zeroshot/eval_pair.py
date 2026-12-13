"""Evaluate Designs 1 and 2 (networks trained as before, on the Testbed A training meshes) on the unstructured
pair at level k, against the classical baselines,
exact averages and error metric of Testbed B.

Usage: python3 eval_pair.py <k> [d2]     (d2: also evaluate Design 2; omit at level 3)
Writes results_his_L<k>.json.
"""
import sys, os, time, json, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_v3 import *
import design1 as D1                     # Testbed A prototype, unmodified
import design2 as D2                     # Testbed A prototype, unmodified

k = int(sys.argv[1]); do_d2 = len(sys.argv) > 2 and sys.argv[2] == "d2"
t0 = time.time()
S, T, O, moms = build_pair(k)
P = MeshPair(S, T, O, moms)
print(f"L{k}: {S.n} -> {T.n}, overlaps {O.nnz}, pair ready {time.time()-t0:.0f}s", flush=True)
w = T.area / T.area.sum()

d1nets = pickle.load(open(os.path.join(HERE, "nets", "d1_nets.pkl"), "rb"))
d2nets = {}
if do_d2:
    seed_list = [int(v) for v in os.environ.get("D2_SEEDS", "0,1,2,3,4").split(",")]
    for s in seed_list:
        f = os.path.join(HERE, "nets", f"d2_nets_s{s}.pkl")
        if os.path.exists(f):
            d2nets[s] = pickle.load(open(f, "rb"))


def prep(x):
    """design1.prep with the Testbed B least squares gradient (three Cartesian components of the tangent gradient)."""
    lo, hi = P.bounds(x); loE, hiE = P.bounds(x, extended=True)
    y1, y2 = P.R1 @ x, P.R2 @ x
    gs = P.R1 @ (P.grad_norm(x) * np.sqrt(P.as_))
    return dict(lo=lo, hi=hi, loE=loE, hiE=hiE, y1=y1, y2=y2, gs=gs, gmin=x.min(), gmax=x.max())


# Design 2 maps for this pair (built once per seed)
d2maps = {}
if d2nets:
    c = D2.Cand(P.src, P.tgt)
    c.q, recall = c.r1_targets(P)
    for s, nets in d2nets.items():
        tb = time.time()
        pA = c.seg_softmax(nets["A"].forward(c.F)[:, 0])
        wA, eA, _ = c.sinkhorn(pA); wB, eB, _ = c.sinkhorn(c.seg_softmax(nets["B"].forward(c.F)[:, 0]))
        wA, wB = c.project(wA), c.project(wB)
        wC = c.project(pA + 0.1 * nets["C"].forward(c.F)[:, 0])
        keep = pA > 0.01
        d2maps[s] = dict(RA=c.matrix(wA), RB=c.matrix(wB), RC=c.matrix(wC), keep=keep,
                         diag=dict(recall=float(recall), edges_per_cell=len(c.r) / c.nt, minA=float(wA.min()),
                                   minB=float(wB.min()), sinkA=float(eA), sinkB=float(eB),
                                   rowsumC=float(np.max(np.abs(np.asarray(c.matrix(wC).sum(1)).ravel() - 1))),
                                   build_s=time.time() - tb))
        print(f"  d2 seed {s} maps built {time.time()-tb:.0f}s, diag {d2maps[s]['diag']}", flush=True)
    cand = c

res = {"level": k, "n_src": S.n, "n_tgt": T.n, "fields": {},
       "d2_diag": {s: m["diag"] for s, m in d2maps.items()}}
for name, fun in field_funs().items():
    x, yt = exact_averages(S, T, k, fun)
    mass = float(P.as_ @ x)
    out = {"FV1": P.fv1(x), "FV2": P.fv2(x), "FV2 unlimited": P.fv2u(x), "FV2+P": P.fv2p(x), "FV2+P2": P.fv2p2(x)}
    assert np.allclose(out["FV2 unlimited"], P.R2 @ x, rtol=1e-12, atol=1e-12 * np.abs(x).max())
    d = prep(x); F, flag = D1.features(P, d)
    for nm, o in (("FV2u+CAAS strict", 0), ("FV2u+CAAS extended", 1), ("FV2u+CAAS global", 2)):
        out[nm] = D1.limited(P, x, d, np.full(T.n, o))
    out["FV2u+oracle limiter"] = D1.limited(P, x, d, np.where(flag, D1.labels(d, yt), 0))
    for s, net in d1nets.items():
        opt = np.zeros(T.n, int)
        if flag.any():
            opt[flag] = np.argmax(net.forward(F[flag]), 1)
        out[f"D1 learned limiter s{s}"] = D1.limited(P, x, d, opt)
    for s, m in d2maps.items():
        lo = np.minimum.reduceat(np.where(m["keep"], x[cand.s], np.inf), cand.indptr[:-1])
        hi = np.maximum.reduceat(np.where(m["keep"], x[cand.s], -np.inf), cand.indptr[:-1])
        out[f"2A s{s}"] = m["RA"] @ x
        out[f"2B s{s}"] = m["RB"] @ x
        out[f"2C+CAAS s{s}"] = caas(m["RC"] @ x, lo, hi, P.at, mass)
        out[f"2C feasible s{s}"] = None
        res.setdefault("c_feasible", {}).setdefault(name, {})[s] = bool(P.at @ lo <= mass + 1e-14 * abs(mass) <= P.at @ hi + 2e-14 * abs(mass))
    rec = {"flagged_fraction": float(flag.mean())}
    for m_, y in out.items():
        if y is None:
            continue
        e = errs(y, yt, w)
        mt = metrics(y, yt, P.at, x, P.as_)
        e.update(cons=float(mt["cons"]), extrema=float(mt["overshoot"] + mt["undershoot"]), L2_norm=float(mt["L2"]))
        rec[m_] = e
    res["fields"][name] = rec
    print(f"  {name:7s} FV2+P2 {rec['FV2+P2']['l2']:.3e} FV2 {rec['FV2']['l2']:.3e} ext {rec['FV2u+CAAS extended']['l2']:.3e} "
          f"D1 s0 {rec['D1 learned limiter s0']['l2']:.3e}" + "".join(f" 2B s{s_} {rec[f'2B s{s_}']['l2']:.3e}" for s_ in d2maps)
          + f"  ({time.time()-t0:.0f}s)", flush=True)
tag = os.environ.get("OUT_TAG", "")
json.dump(res, open(os.path.join(HERE, f"results_his_L{k}{tag}.json"), "w"), indent=1)
print(f"done {time.time()-t0:.0f}s", flush=True)
