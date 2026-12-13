"""Classical maps on the shallow water test snapshots at structured levels 0 to 3 (the learned models exist at 0 and 1).
Truth: T85 snapshot synthesized spectrally on an equiangular grid of 512 2^k x 1024 2^k points, then exact cell
averages of that grid. Velocity in latitude longitude components, as for the learned models.
Usage: python swe_refine.py <level> <n_snapshots>"""
import sys, json, os, time, numpy as np, torch, torch_harmonics as th
import ops, analytic as an
from hoproj import HOStructuredLU
torch.set_num_threads(2)
k, nsnap = int(sys.argv[1]), int(sys.argv[2])
D = np.load("data/test.npy")
idx = np.arange(len(D)) if nsnap >= len(D) else np.concatenate([np.arange(r * 8, r * 8 + nsnap // 8) for r in range(8)])
ns_, nt_ = 32 * 2 ** k, 72 * 2 ** k
src = ops.gauss_grid(ns_, 2 * ns_); tgt = ops.gauss_grid(nt_, 2 * nt_, (1 / 3) * ops.TWO_PI / (2 * nt_))
NL = 512 * 2 ** k; fine = ops.equiangular_grid(NL, 2 * NL)
sht = th.RealSHT(128, 256, lmax=86, mmax=86, grid="equiangular").double()
isht = th.InverseRealSHT(NL, 2 * NL, lmax=86, mmax=86, grid="equiangular").double()
F2S, F2T, T = ops.Transfer(fine, src), ops.Transfer(fine, tgt), ops.Transfer(src, tgt)
H = HOStructuredLU(src, tgt); Lphi, Llam = ops.bilinear_matrices(src, tgt)
w = tgt.area / tgt.area.sum(); mu = tgt.mu_c[:, None]
meth = {"FV1": T.W, "FV2": T.fv2, "FV2+P": lambda x: T.project(T.fv2(x), x), "FV2+P2": lambda x: H.project(T.fv2(x), x),
        "bilinear": lambda x: Lphi @ x @ Llam.T}
FL = ["shf", "lhf", "u3"]
E = {m: {f: [] for f in FL} for m in list(meth) + ["oracle"]}
t0 = time.time()
for i in idx:
    up = isht(sht(torch.tensor(D[i]))).numpy()
    X = [F2S.W(f) for f in up]; U = [F2T.W(f) for f in up]
    Ft = an.fluxes3(up[0], up[1], up[2], fine.mu_c[:, None]); Ft = {f: F2T.W(Ft[f]) for f in FL}
    del up
    for m, fn in list(meth.items()) + [("oracle", None)]:
        Y = U if fn is None else [fn(x) for x in X]
        F = an.fluxes3(Y[0], Y[1], Y[2], mu)
        for f in FL:
            e = F[f] - Ft[f]; mm = np.sum(w * Ft[f])
            E[m][f].append(float(np.sqrt(np.sum(w * e ** 2) / np.sum(w * (Ft[f] - mm) ** 2))))
out = json.load(open("results_swe_refine.json")) if os.path.exists("results_swe_refine.json") else {}
out[str(k)] = {"n_snap": len(idx), "snapshots": idx.tolist(), "seconds": time.time() - t0,
               "mean": {m: {f: float(np.mean(E[m][f])) for f in FL} for m in E}, "per_snapshot": E}
json.dump(out, open("results_swe_refine.json", "w"), indent=1)
print(k, len(idx), f"{time.time()-t0:.0f}s", {m: round(out[str(k)]['mean'][m]['shf'], 4) for m in E}, flush=True)
