"""Timing on an otherwise idle machine (2 cores): classical operators at levels 0 to 3, the shallow water atmosphere
per model hour at the matching source resolution, and learned inference for every trained model.
Times are per coupling event for 3 fields (h, u, v); medians over repetitions."""
import json, os, pickle, time, numpy as np, torch, torch_harmonics as th
import ops
from umesh import UTransfer, build_fv2_fast, fv2_fast
from hoproj import HOStructured, HOUnstructured

torch.set_num_threads(2)


def med(fn, reps):
    fn(); ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


out = {"structured": {}, "unstructured": {}, "atmosphere": {}, "learned": {}}
for k in [0, 1, 2, 3]:
    reps = [20, 10, 5, 3][k]
    ns_, nt_ = 32 * 2 ** k, 72 * 2 ** k
    src = ops.gauss_grid(ns_, 2 * ns_); tgt = ops.gauss_grid(nt_, 2 * nt_, (1 / 3) * ops.TWO_PI / (2 * nt_))
    T = ops.Transfer(src, tgt); H = HOStructured(src, tgt); Lphi, Llam = ops.bilinear_matrices(src, tgt)
    sht = th.RealSHT(ns_, 2 * ns_, lmax=ns_, mmax=ns_, grid="legendre-gauss").double()
    isht = th.InverseRealSHT(nt_, 2 * nt_, lmax=ns_, mmax=ns_, grid="legendre-gauss").double()
    X = np.random.default_rng(0).normal(size=(3, ns_, 2 * ns_))
    Z = np.stack([T.fv2(c) for c in X])
    r = {"n_src": ns_ * 2 * ns_, "n_tgt": nt_ * 2 * nt_}
    r["FV1"] = med(lambda: [T.W(c) for c in X], reps)
    r["FV2"] = med(lambda: [T.fv2(c) for c in X], reps)
    r["P"] = med(lambda: [T.project(Z[c], X[c]) for c in range(3)], reps)
    r["P2"] = med(lambda: [H.project(Z[c], X[c]) for c in range(3)], max(2, reps // 3))
    r["bilinear"] = med(lambda: [Lphi @ c @ Llam.T for c in X], reps)
    r["spectral"] = med(lambda: isht(sht(torch.tensor(X))), reps)
    out["structured"][k] = r; print("structured", k, {a: (round(b * 1e3, 3) if isinstance(b, float) else b) for a, b in r.items()}, flush=True)
    path = "data/umesh.pkl" if k == 0 else f"data/umesh_L{k}.pkl"
    S, Tm, O, moms, Lm = pickle.load(open(path, "rb"))
    U = UTransfer(S, Tm, O, moms); build_fv2_fast(U); Hu = HOUnstructured(S, Tm, O, moms)
    X = np.random.default_rng(0).normal(size=(S.n, 3)); Z = fv2_fast(U, X)
    r = {"n_src": S.n, "n_tgt": Tm.n}
    r["FV1"] = med(lambda: U.W @ X, reps); r["FV2"] = med(lambda: fv2_fast(U, X), reps)
    r["P"] = med(lambda: U.project(Z, X), reps); r["P2"] = med(lambda: Hu.project(Z, X), reps)
    r["linear"] = med(lambda: Lm @ X, reps)
    out["unstructured"][k] = r; print("unstructured", k, {a: (round(b * 1e3, 3) if isinstance(b, float) else b) for a, b in r.items()}, flush=True)
    del U, Hu, S, Tm, O, moms, Lm
    # atmosphere: one model hour at the source resolution (time step scaled with grid spacing)
    from torch_harmonics.examples import ShallowWaterSolver
    nlat = ns_; dt = 150.0 * 128 / nlat; steps = int(round(3600 / dt))
    s = ShallowWaterSolver(nlat, 2 * nlat, dt, lmax=int(nlat * 2 / 3), mmax=int(nlat * 2 / 3), grid="equiangular").double()
    u = s.random_initial_condition(mach=1.0); s.timestep(u, 2)
    out["atmosphere"][k] = {"nlat": nlat, "dt": dt, "steps_per_hour": steps, "seconds_per_hour": med(lambda: s.timestep(u, steps), 3 if k < 3 else 1)}
    print("atmosphere", out["atmosphere"][k], flush=True)
    json.dump(out, open("results_timing.json", "w"), indent=1)

from learned import Setup
models = [("structured", "sfno", 0, "sfno_models_e40.pt", "SFNO+P"), ("unstructured", "gnn", 0, "gnn_models_e20.pt", "GNN+P"),
          ("structured", "gnn", 0, "gnn_structured.pt", None), ("unstructured", "sfno", 0, "sfno_unstructured.pt", None),
          ("structured", "gnn", 1, "gnn_structured_L1.pt", None), ("unstructured", "gnn", 1, "gnn_unstructured_L1.pt", None)]
for kind, arch, lev, path, key in models:
    if not os.path.exists(path):
        continue
    s = Setup(kind, arch, lev); s.build_model(); s.load_weights(path, key)
    x = s.swe("test")["X"][0]; b = s.fv2(x)
    with torch.no_grad():
        t_c = med(lambda: s.fwd(b[None], x[None]), 10)
        t_u = med(lambda: s.fwd(b[None], x[None], constrained=False), 10)
    out["learned"][f"{arch}_{kind}_L{lev}"] = {"with_projection": t_c, "network_only": t_u, "n_tgt": s.n}
    print(arch, kind, lev, round(t_c * 1e3, 1), "ms", flush=True)
    json.dump(out, open("results_timing.json", "w"), indent=1)
