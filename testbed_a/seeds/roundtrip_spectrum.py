"""E7: spectral view of repeated two way remapping between jit2500 and vr4000.
For each linear map X in {R1, R2 (unlimited), 2A, 2B, 2C (no CAAS)} the round trip operator is
T_X = X(vr4000->jit2500) X(jit2500->vr4000), acting on jit2500 cell averages. We report
  (a) the amplification g_l = ||T y||/||y|| (area weighted) for cell averages y of real spherical
      harmonics of degree l (m = 0, l//2 and l, real and imaginary parts), after 1 and 100 round trips;
  (b) the leading eigenvalues of T (all have eigenvalue 1 on constants since every map is consistent
      and conservative).
Matrices come from seeds_d2.py (one set per seed)."""
import os, sys, glob, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prototype"))
import numpy as np, scipy.sparse as sp
from scipy.special import sph_harm_y
from remap_core import Quadrature, Mesh, jittered, TEST_FIELDS, metrics

t0 = time.time()
quad = Quadrature(2 ** 22)
mesh = Mesh(jittered(2500, 1), quad, "jit2500")
as_ = np.load("maps/jit2500_vr4000_as.npy")
assert np.allclose(as_, mesh.area), "mesh areas differ from the saved map areas"
p = quad.p
theta = np.arccos(np.clip(p[:, 2], -1, 1)); phi = np.arctan2(p[:, 1], p[:, 0])
LMAX = 40
Y = {}
for l in range(1, LMAX + 1):
    fs = []
    for m in sorted({0, (l + 1) // 2, l}):
        v = sph_harm_y(l, m, theta, phi)
        fs.append(mesh.averages(v.real))
        if m > 0: fs.append(mesh.averages(v.imag))
    Y[l] = np.stack(fs, 1)
print(f"harmonics {time.time()-t0:.0f}s", flush=True)

def norm(v): return np.sqrt(np.sum(as_[:, None] * v ** 2, 0))
seeds = sorted({int(f.split("_s")[-1][:-4]) for f in glob.glob("maps/jit2500_vr4000_B_s*.npz")})
out = {"seeds": seeds, "lmax": LMAX, "gain1": {}, "gain100": {}, "eig": {}, "drift100": {}}
X0 = {k: mesh.averages(TEST_FIELDS[k](p)) for k in ("Y2_2", "bell")}
for X in ("R1", "R2", "A", "B", "C"):
    for s in seeds:
        if X in ("R1", "R2") and s != seeds[0]: continue
        F = sp.load_npz(f"maps/jit2500_vr4000_{X}_s{s}.npz"); Bk = sp.load_npz(f"maps/vr4000_jit2500_{X}_s{s}.npz")
        T = (Bk @ F).tocsr()
        g1, g100 = [], []
        for l in range(1, LMAX + 1):
            y = Y[l]; n0 = norm(y)
            z = T @ y; g1.append(float(np.mean(norm(z) / n0)))
            for _ in range(99): z = T @ z
            g100.append(float(np.mean(norm(z) / n0)))
        dr = {}
        for fk, x0 in X0.items():
            x = x0.copy()
            for _ in range(100): x = T @ x
            dr[fk] = metrics(x, x0, as_, x0, as_)["L2"]
        ev = np.linalg.eigvals(T.toarray())
        ev = ev[np.argsort(-np.abs(ev))]
        key = X if X in ("R1", "R2") else f"{X}_s{s}"
        out["gain1"][key], out["gain100"][key] = g1, g100
        out["drift100"][key] = dr
        out["eig"][key] = dict(top=[[float(e.real), float(e.imag)] for e in ev[:12]],
                               max_abs_nontrivial=float(np.abs(ev[1])), n_abs_gt1=int(np.sum(np.abs(ev) > 1 + 1e-10)),
                               max_imag=float(np.max(np.abs(ev.imag))))
        print(f"{key:6s} g1 l=2 {g1[1]:.4f} l=8 {g1[7]:.4f} l=16 {g1[15]:.4f} l=32 {g1[31]:.4f} | g100 l=2 {g100[1]:.4f} "
              f"l=4 {g100[3]:.4f} l=8 {g100[7]:.4f} | |lam2| {np.abs(ev[1]):.5f} #|lam|>1 {out['eig'][key]['n_abs_gt1']} | drift Y22 {dr['Y2_2']:.4e} bell {dr['bell']:.4e}", flush=True)
json.dump(out, open("results_roundtrip_spectrum.json", "w"))
print(f"total {time.time()-t0:.0f}s")
