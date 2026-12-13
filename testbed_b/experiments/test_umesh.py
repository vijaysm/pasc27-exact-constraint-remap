import time, numpy as np
from umesh import *
from umesh import _norm
t0 = time.time()
S = cubed_sphere(16); T = voronoi_mesh(5)
print(S.name, S.n, T.name, T.n, "areas sum - 4pi:", S.area.sum() - 4*np.pi, T.area.sum() - 4*np.pi, f"{time.time()-t0:.1f}s")
# vector area formula vs Monte Carlo on one cell
rng = np.random.default_rng(0)
P = T.polys[100]; c = T.center[100]
X = _norm(rng.normal(size=(2_000_000, 3)))
X = X[X @ c > np.cos(T.radius[100] * 1.05)]
inside = np.ones(len(X), bool)
for a, b in zip(P, np.roll(P, -1, 0)):
    inside &= (X @ np.cross(a, b)) >= 0
frac = 4*np.pi / 2_000_000
print("MC area / exact:", inside.sum()*frac / T.area[100], " MC moment err:", np.abs(X[inside].sum(0)*frac - T.moment[100]).max() / np.linalg.norm(T.moment[100]))
t0 = time.time(); O, moms = overlaps(S, T); print("overlaps", O.nnz, f"{time.time()-t0:.1f}s")
print("row sums vs source areas:", np.abs(np.asarray(O.sum(1)).ravel() - S.area).max(), " col sums vs target areas:", np.abs(np.asarray(O.sum(0)).ravel() - T.area).max())
U = UTransfer(S, T, O, moms)
x = rng.normal(size=S.n)
print("FV1 global:", abs(T.area @ (U.W @ x) - S.area @ x))
y = U.project(U.W @ x + rng.normal(size=T.n), x)
print("proj: |Ay-x| max", np.abs(U.A @ y - x).max(), " global", abs(T.area @ y - S.area @ x))
y2 = U.fv2(x); print("FV2 global:", abs(T.area @ y2 - S.area @ x), " bounds:", y2.min() >= x.min()-1e-12, y2.max() <= x.max()+1e-12)
# FV2 exact for linear functions of position: f = z (cell averages exact = cent3_z)
xs = S.cent3[:, 2]
print("FV2 unlimited exact for f=z:", np.abs(U.fv2(xs, limit=False) - T.cent3[:, 2]).max(), " FV1:", np.abs(U.W @ xs - T.cent3[:, 2]).max())
Lm = linear_interp_matrix(S, T); print("linear reproduces constants:", np.abs(Lm @ np.ones(S.n) - 1).max())
np.savez("data/umesh_ops.npz")
import pickle; pickle.dump((S, T, O, moms, Lm), open("data/umesh.pkl", "wb"))
print("total", f"{time.time()-t0:.0f}s")
