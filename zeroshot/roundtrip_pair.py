"""Round trip spectrum on the level 0 pair (cubed sphere ne16, 1536 cells <-> icosahedral Voronoi
level 5, 10242 cells, exact overlaps). Same analysis as neural-remap-experiments/roundtrip_spectrum.py
(E7), now on the Testbed B meshes, with the FV2+P2 forward map paired with the first order conservative map
back, which is the round trip of the stage 3 script testbed_b/experiments/extra_eval.py (x_{n+1} = A F(x_n)).

Round trip operators T = Back @ Fwd on source (cubed sphere) cell averages:
  FV1:          R1 both ways
  FV2u:         unlimited FV2 both ways (linear)
  FV2u|FV1:     forward FV2 (unlimited), back by FV1 aggregation
  FV2u+P2|FV1:  forward FV2 (unlimited) + P2, back by FV1 aggregation (FV2u+P|FV1 is exactly the identity)
  2A, 2B, 2C:   the learned maps both ways (no CAAS, so T is linear), five seeds
Gain g_l = ||T y|| / ||y|| (area weighted) for exact cell averages y of real spherical harmonics of
degree l (m = 0, ceil(l/2), l; real and imaginary parts), after 1 and 100 round trips; leading
eigenvalues; drift of Y22 and hills after 100 round trips in the relative L2 metric about the mean.
"""
import sys, os, time, json, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_v3 import *
import design2 as D2
from scipy.special import sph_harm_y

t0 = time.time()
S, T, O, (rows, cols, mom) = build_pair(0)
F = MeshPair(S, T, O, (rows, cols, mom))
B = MeshPair(T, S, O.T.tocsr(), (cols, rows, mom), proj=False)
aS = S.area
LMAX = 40
Y = {}
for l in range(1, LMAX + 1):
    fs = []
    for m in sorted({0, (l + 1) // 2, l}):
        fr = lambda la, lo, m=m: sph_harm_y(l, m, np.pi / 2 - la, lo).real
        fs.append(an.unstructured_avg(S, fr, refine=2))
        if m > 0:
            fi = lambda la, lo, m=m: sph_harm_y(l, m, np.pi / 2 - la, lo).imag
            fs.append(an.unstructured_avg(S, fi, refine=2))
    Y[l] = np.stack(fs, 1)
print(f"harmonics {time.time()-t0:.0f}s", flush=True)
X0 = {n: an.unstructured_avg(S, lambda la, lo, n=n: an.scalar(n, la, lo), refine=2) for n in ("Y22", "hills")}


def norm(v):
    return np.sqrt(np.sum(aS[:, None] * v ** 2, 0))


# P2 after unlimited FV2 is linear in x: build its matrix column by column would be costly; apply as an operator
class Op:
    def __init__(self, f): self.f = f
    def __matmul__(self, v):
        if v.ndim == 1: return self.f(v)
        return np.stack([self.f(v[:, j]) for j in range(v.shape[1])], 1)


ops_ = {"FV1": (F.R1, B.R1), "FV2u": (F.R2, B.R2), "FV2u|FV1": (F.R2, B.R1),
        "FV2u+P2|FV1": (Op(lambda x: F.H.project(F.R2 @ x, x)), B.R1)}
cF, cB = D2.Cand(F.src, F.tgt), D2.Cand(B.src, B.tgt)
for s in range(5):
    f = os.path.join(HERE, "nets", f"d2_nets_s{s}.pkl")
    if not os.path.exists(f):
        continue
    nets = pickle.load(open(f, "rb"))
    mats = {}
    for tag, c in (("F", cF), ("B", cB)):
        pA = c.seg_softmax(nets["A"].forward(c.F)[:, 0])
        wA = c.project(c.sinkhorn(pA)[0]); wB = c.project(c.sinkhorn(c.seg_softmax(nets["B"].forward(c.F)[:, 0]))[0])
        wC = c.project(pA + 0.1 * nets["C"].forward(c.F)[:, 0])
        mats[tag] = {"A": c.matrix(wA), "B": c.matrix(wB), "C": c.matrix(wC)}
    for X in "ABC":
        ops_[f"{X}_s{s}"] = (mats["F"][X], mats["B"][X])
print(f"maps {time.time()-t0:.0f}s: {list(ops_)}", flush=True)

out = {"lmax": LMAX, "n_src": S.n, "n_tgt": T.n, "gain1": {}, "gain100": {}, "eig": {}, "drift100": {}, "onestep": {}}
w = aS / aS.sum()
for key, (Fw, Bk) in ops_.items():
    step = lambda v: Bk @ (Fw @ v)
    g1, g100 = [], []
    for l in range(1, LMAX + 1):
        y = Y[l]; n0 = norm(y); z = step(y); g1.append(float(np.mean(norm(z) / n0)))
        for _ in range(99):
            z = step(z)
        g100.append(float(np.mean(norm(z) / n0)))
    dr = {}
    for fk, x0 in X0.items():
        x = x0.copy()
        for _ in range(100):
            x = step(x)
        dr[fk] = errs(x, x0, w)["l2"]
    Tm = step(np.eye(S.n))
    ev = np.linalg.eigvals(Tm); ev = ev[np.argsort(-np.abs(ev))]
    out["gain1"][key], out["gain100"][key], out["drift100"][key] = g1, g100, dr
    out["eig"][key] = dict(max_abs_nontrivial=float(np.abs(ev[1])), n_abs_gt1=int(np.sum(np.abs(ev) > 1 + 1e-10)),
                           max_abs=float(np.abs(ev[0])))
    print(f"{key:12s} g1 l=2 {g1[1]:.4f} l=8 {g1[7]:.4f} l=16 {g1[15]:.4f} l=32 {g1[31]:.4f} | g100 l=2 {g100[1]:.4f} "
          f"l=4 {g100[3]:.4f} l=8 {g100[7]:.4f} | |lam1| {np.abs(ev[0]):.6f} |lam2| {np.abs(ev[1]):.5f} #>1 {out['eig'][key]['n_abs_gt1']}"
          f" | drift Y22 {dr['Y22']:.3e} hills {dr['hills']:.3e} ({time.time()-t0:.0f}s)", flush=True)
json.dump(out, open(os.path.join(HERE, "results_roundtrip_his.json"), "w"))
print(f"total {time.time()-t0:.0f}s")
