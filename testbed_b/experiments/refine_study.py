"""Uniform refinement study (levels 0 to 3) for the structured and unstructured mesh pairs.

Structured level k: Gauss cells (32 2^k) x (64 2^k) -> (72 2^k) x (144 2^k), target longitudes offset by 1/3 cell.
Unstructured level k: cubed sphere ne 16 2^k -> icosahedral Voronoi level 5+k.
Classical operators on analytic scalars (Y22, Y16_32, hills, cap) and analytic states (TC2, RH4, rescaled to the
training amplitudes), with exact cell averages by quadrature. Cost per field per coupling event, and the cost of
one hour of the shallow water atmosphere at the matching source resolution.
Usage: python refine_study.py build | classical | atmcost
"""
import json, os, pickle, sys, time, numpy as np, torch, torch_harmonics as th
import scipy.sparse as sp
from scipy.spatial import ConvexHull, cKDTree
import ops, analytic as an
from umesh import cubed_sphere, voronoi_mesh, overlaps, UTransfer, build_fv2_fast, fv2_fast, _norm
from hoproj import HOStructured, HOUnstructured

torch.set_num_threads(2)
LEVELS = [int(v) for v in os.environ.get("LEVELS", "0,1,2,3").split(",")]
STATS = None


def train_stats():
    d = np.load("data/s_train.npz")["U"]
    return {"h_mean": float(d[:, 0].mean()), "h_std": float(d[:, 0].std()), "uv_std": float(np.sqrt(0.5 * (d[:, 1].var() + d[:, 2].var())))}


def rescaled_state_fun(name):
    """Affine rescaling of an analytic state to the training amplitudes (constants from a fine quadrature)."""
    g = ops.gauss_grid(256, 512)
    S = an.structured_avg(g, lambda la, lo: an.state(name, la, lo), nq=3)
    _, ref = an.rescale_state(S, STATS, g.area)
    hm, hs, us = ref["h_mean"], ref["h_std"], ref["uv_std"]

    def f(la, lo):
        h, u, v = an.state(name, la, lo)
        return np.stack([STATS["h_mean"] + (h - hm) * STATS["h_std"] / hs, u * STATS["uv_std"] / us, v * STATS["uv_std"] / us])
    return f


def with_fluxes(sf):
    """Returns h, the Cartesian velocity (Vx, Vy, Vz) and the three fluxes at quadrature points.
    Velocity is carried in Cartesian components (the cart3d option of the CIME coupler) so that a cell
    containing a pole does not average rotating lat lon components to zero."""
    def f(la, lo):
        h, u, v = sf(la, lo)
        F = an.fluxes3(h, u, v, np.sin(la))
        sl, cl, so, co = np.sin(la), np.cos(la), np.sin(lo), np.cos(lo)
        V = np.stack([-u * so - v * sl * co, u * co - v * sl * so, v * cl])
        return np.stack([h, V[0], V[1], V[2], F["shf"], F["lhf"], F["u3"]])
    return f


def tangential_speed(V, r):
    """|V - (V.r) r| with V of shape (3, ...) and unit centre vectors r of shape (3, ...)."""
    Vt = V - np.sum(V * r, axis=0, keepdims=True) * r
    return np.sqrt(np.sum(Vt ** 2, axis=0))


def linear_matrix_fast(src_pts, tgt_pts):
    hull = ConvexHull(src_pts); tri = hull.simplices
    M = np.transpose(src_pts[tri], (0, 2, 1)); Minv = np.linalg.inv(M)
    tc = _norm(src_pts[tri].mean(1))
    _, cand = cKDTree(tc).query(tgt_pts, k=12)
    W = np.einsum("nkij,nj->nki", Minv[cand], tgt_pts)
    ok = np.all(W >= -1e-12, axis=2); first = np.argmax(ok, axis=1)
    assert ok[np.arange(len(tgt_pts)), first].all()
    t = cand[np.arange(len(tgt_pts)), first]; w = W[np.arange(len(tgt_pts)), first]; w /= w.sum(1, keepdims=True)
    rows = np.repeat(np.arange(len(tgt_pts)), 3)
    return sp.csr_matrix((w.ravel(), (rows, tri[t].ravel())), shape=(len(tgt_pts), len(src_pts)))


def upath(k):
    return "data/umesh.pkl" if k == 0 else f"data/umesh_L{k}.pkl"


def build():
    for k in LEVELS:
        if os.path.exists(upath(k)) and k > 0:
            print("exists", upath(k)); continue
        if k == 0:
            continue
        t0 = time.time()
        S = cubed_sphere(16 * 2 ** k); T = voronoi_mesh(5 + k)
        O, moms = overlaps(S, T)
        Lm = linear_matrix_fast(S.center, T.center)
        pickle.dump((S, T, O, moms, Lm), open(upath(k), "wb"))
        print(f"level {k}: {S.n} -> {T.n}, overlaps {O.nnz}, row/col sum errors "
              f"{np.abs(np.asarray(O.sum(1)).ravel()-S.area).max():.1e}/{np.abs(np.asarray(O.sum(0)).ravel()-T.area).max():.1e}, {time.time()-t0:.0f}s", flush=True)


def timeit(fn, reps=10):
    fn(); ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def errs(Y, Yt, w):
    m = np.sum(w * Yt)
    return {"l2": float(np.sqrt(np.sum(w * (Y - Yt) ** 2) / np.sum(w * (Yt - m) ** 2))),
            "linf": float(np.abs(Y - Yt).max() / np.abs(Yt - m).max())}


def classical():
    out = {"structured": {}, "unstructured": {}}
    sfuns = {n: rescaled_state_fun(n) for n in an.STATES}
    for k in LEVELS:
        # ------------------------------------------------------------ structured
        ns_, nt_ = 32 * 2 ** k, 72 * 2 ** k
        src = ops.gauss_grid(ns_, 2 * ns_); tgt = ops.gauss_grid(nt_, 2 * nt_, (1 / 3) * ops.TWO_PI / (2 * nt_))
        T = ops.Transfer(src, tgt); Lphi, Llam = ops.bilinear_matrices(src, tgt)
        sht = th.RealSHT(ns_, 2 * ns_, lmax=ns_, mmax=ns_, grid="legendre-gauss").double()
        isht = th.InverseRealSHT(nt_, 2 * nt_, lmax=ns_, mmax=ns_, grid="legendre-gauss").double()
        ph = torch.exp(1j * torch.arange(ns_, dtype=torch.float64) * tgt.lam_c[0])
        H = HOStructured(src, tgt)
        meth = {"FV1": T.W, "FV1+P": lambda x: T.project(T.W(x), x), "FV2": T.fv2, "FV2+P": lambda x: T.project(T.fv2(x), x),
                "FV2+P2": lambda x: H.project(T.fv2(x), x),
                "bilinear": lambda x: Lphi @ x @ Llam.T, "spectral": lambda x: isht(sht(torch.tensor(x)) * ph).numpy()}
        w = tgt.area / tgt.area.sum(); rec = {"n_src": src.nlat * src.nlon, "n_tgt": tgt.nlat * tgt.nlon, "scalars": {}, "states": {}, "time": {}}
        xs = src.mu_c[:, None] * np.ones((1, src.nlon))
        rec["time"] = "see results_timing.json"
        for name in an.SCALARS:
            fun = lambda la, lo, n=name: an.scalar(n, la, lo)
            x = an.structured_avg(src, fun, nq=8 if name == "cap" else 4); yt = an.structured_avg(tgt, fun, nq=8 if name == "cap" else 4)
            rec["scalars"][name] = {m: errs(f(x), yt, w) for m, f in meth.items()}
            rec["scalars"][name]["cons_FV2+P_cell"] = float(np.abs(T.A(meth["FV2+P"](x)) - x).max())
            y2 = meth["FV2+P2"](x)
            rec["scalars"][name]["cons_FV2+P2_global"] = float(abs(np.sum(tgt.area * y2) - np.sum(src.area * x)) / np.sum(src.area * np.abs(x)))
        for name in an.STATES:
            ff = with_fluxes(sfuns[name])
            X = an.structured_avg(src, ff, nq=4)[:4]; Yt = an.structured_avg(tgt, ff, nq=4)
            la, lo = tgt.lat_c[:, None] * np.ones((1, tgt.nlon)), np.ones((tgt.nlat, 1)) * tgt.lam_c[None, :]
            rc = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
            r = {}
            for m, f in meth.items():
                Y = np.stack([f(X[c]) for c in range(4)])
                F = an.fluxes3(Y[0], tangential_speed(Y[1:4], rc), 0.0, tgt.mu_c[:, None])
                r[m] = {fl: errs(F[fl], Yt[4 + i], w)["l2"] for i, fl in enumerate(["shf", "lhf", "u3"])}
                r[m]["h"] = errs(Y[0], Yt[0], w)["l2"]
            F = an.fluxes3(Yt[0], tangential_speed(Yt[1:4], rc), 0.0, tgt.mu_c[:, None])
            r["oracle"] = {fl: errs(F[fl], Yt[4 + i], w)["l2"] for i, fl in enumerate(["shf", "lhf", "u3"])}
            rec["states"][name] = r
        out["structured"][k] = rec
        print("structured level", k, rec["n_src"], "->", rec["n_tgt"], {m: round(rec["scalars"]["Y16_32"][m]["l2"], 5) for m in meth},
              {m: round(rec["states"]["RH4"][m]["shf"], 4) for m in meth}, flush=True)
        # ------------------------------------------------------------ unstructured
        S, Tm, O, moms, Lm = pickle.load(open(upath(k), "rb"))
        U = UTransfer(S, Tm, O, moms); build_fv2_fast(U); H = HOUnstructured(S, Tm, O, moms)
        umeth = {"FV1": lambda x: U.W @ x, "FV1+P": lambda x: U.project(U.W @ x, x), "FV2": lambda x: fv2_fast(U, x),
                 "FV2+P": lambda x: U.project(fv2_fast(U, x), x), "FV2+P2": lambda x: H.project(fv2_fast(U, x), x),
                 "linear": lambda x: Lm @ x}
        w = Tm.area / Tm.area.sum(); rec = {"n_src": S.n, "n_tgt": Tm.n, "scalars": {}, "states": {}, "time": {}}
        xs = S.center[:, 2].copy()
        rec["time"] = "see results_timing.json"
        ref = 1 if k <= 1 else 0
        for name in an.SCALARS:
            fun = lambda la, lo, n=name: an.scalar(n, la, lo)
            x = an.unstructured_avg(S, fun, refine=ref + 1); yt = an.unstructured_avg(Tm, fun, refine=ref)
            rec["scalars"][name] = {m: errs(f(x), yt, w) for m, f in umeth.items()}
            rec["scalars"][name]["cons_FV2+P_cell"] = float(np.abs(U.A @ umeth["FV2+P"](x) - x).max())
            y2 = umeth["FV2+P2"](x)
            rec["scalars"][name]["cons_FV2+P2_global"] = float(abs(Tm.area @ y2 - S.area @ x) / (S.area @ np.abs(x)))
        for name in an.STATES:
            ff = with_fluxes(sfuns[name])
            X = an.unstructured_avg(S, ff, refine=ref + 1)[:4]; Yt = an.unstructured_avg(Tm, ff, refine=ref)
            rc = Tm.center.T
            r = {}
            for m, f in umeth.items():
                Y = np.stack([f(X[c]) for c in range(4)])
                F = an.fluxes3(Y[0], tangential_speed(Y[1:4], rc), 0.0, Tm.mu)
                r[m] = {fl: errs(F[fl], Yt[4 + i], w)["l2"] for i, fl in enumerate(["shf", "lhf", "u3"])}
                r[m]["h"] = errs(Y[0], Yt[0], w)["l2"]
            F = an.fluxes3(Yt[0], tangential_speed(Yt[1:4], rc), 0.0, Tm.mu)
            r["oracle"] = {fl: errs(F[fl], Yt[4 + i], w)["l2"] for i, fl in enumerate(["shf", "lhf", "u3"])}
            rec["states"][name] = r
        out["unstructured"][k] = rec
        print("unstructured level", k, S.n, "->", Tm.n, {m: round(rec["scalars"]["Y16_32"][m]["l2"], 5) for m in umeth},
              {m: round(rec["states"]["RH4"][m]["shf"], 4) for m in umeth}, flush=True)
        json.dump(out, open("results_refine_classical.json", "w"), indent=1)


def atmcost():
    """Wall time of one model hour of the torch-harmonics shallow water atmosphere at the source resolution of
    each structured level (time step scaled with grid spacing, 150 s at 128 latitudes)."""
    from torch_harmonics.examples import ShallowWaterSolver
    res = {}
    for k in LEVELS:
        nlat = 32 * 2 ** k; dt = 150.0 * 128 / nlat; steps = int(round(3600 / dt))
        s = ShallowWaterSolver(nlat, 2 * nlat, dt, lmax=int(nlat * 2 / 3), mmax=int(nlat * 2 / 3), grid="equiangular").double()
        u = s.random_initial_condition(mach=1.0); s.timestep(u, 2)
        reps = 3 if nlat <= 128 else 1
        ts = []
        for _ in range(reps):
            t = time.perf_counter(); s.timestep(u, steps); ts.append(time.perf_counter() - t)
        res[k] = {"nlat": nlat, "dt": dt, "steps_per_hour": steps, "seconds_per_hour": float(np.median(ts))}
        print(res[k], flush=True)
    json.dump(res, open("results_atmcost.json", "w"), indent=1)


if __name__ == "__main__":
    if os.path.exists("data/s_train.npz"):
        STATS = train_stats()
    {"build": build, "classical": classical, "atmcost": atmcost}[sys.argv[1]]()
