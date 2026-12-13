"""Checks of tproj.SparseProjector: the three solvers agree, A y = x holds, the gradient is the adjoint (gradcheck),
and on the structured pair with piecewise constant A it agrees with the separable projection of ops.Transfer.
Runs on CPU; pass 'cuda' as argument to also test on the GPU.  Usage: python test_tproj.py [cuda]
"""
import sys, numpy as np, scipy.sparse as sp, torch, ops
from hoproj import HOStructuredLU
from tproj import SparseProjector

devs = ["cpu"] + sys.argv[1:]
src = ops.gauss_grid(32, 64); tgt = ops.gauss_grid(72, 144, (1 / 3) * ops.TWO_PI / 144)
T = ops.Transfer(src, tgt); W, A, AtD, lu = T.sparse_operators()
A2 = HOStructuredLU(src, tgt, factor=False).A2m
dT = tgt.area.ravel(); rng = np.random.default_rng(0)
x = rng.normal(size=(2, 3, A.shape[0])); z = rng.normal(size=(2, 3, A.shape[1]))
ok = True
for dev in devs:
    for name, Am in [("A", A), ("A2", A2)]:
        ys = {}
        for solver in ["lu", "chol", "cg"]:
            P = SparseProjector(Am, dT, dev, solver)
            Z, X = torch.tensor(z, device=dev), torch.tensor(x, device=dev)
            Y = P.apply(Z, X); ys[solver] = Y.cpu().numpy()
            dcons = (P.aggregate(Y) - X).abs().max().item()
            print(f"{dev} {name} {solver}: max|Ay-x| = {dcons:.2e}" + (f"  cg iters {P.last_iters}" if solver == "cg" else ""))
            ok &= dcons < 1e-9
        for sv in ["chol", "cg"]:
            d = np.abs(ys[sv] - ys["lu"]).max(); print(f"   {sv} vs lu: {d:.2e}"); ok &= d < 1e-9
        # gradient: adjoint of the projection, compared with finite differences on a small problem
        P = SparseProjector(Am, dT, dev, "chol" if dev != "cpu" else "lu")
        Zs = torch.tensor(z[:1, :1], device=dev, requires_grad=True); Xs = torch.tensor(x[:1, :1], device=dev)
        ok &= torch.autograd.gradcheck(lambda q: P.apply(q, Xs)[..., :50].sum(-1), (Zs,), eps=1e-6, atol=1e-6, fast_mode=True)
    # separable form (round 4 code) vs sparse form for the piecewise constant A
    P = SparseProjector(A, dT, dev, "lu")
    Ysep = np.stack([[T.project(z[b, c].reshape(tgt.shape), x[b, c].reshape(src.shape)).ravel() for c in range(3)] for b in range(2)])
    d = np.abs(P.apply(torch.tensor(z, device=dev), torch.tensor(x, device=dev)).cpu().numpy() - Ysep).max()
    print(f"{dev} separable vs sparse P: {d:.2e}"); ok &= d < 1e-9
print("ALL OK" if ok else "FAILED")
