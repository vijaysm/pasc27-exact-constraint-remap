"""Convergence under refinement, beyond the training resolutions (training meshes have
864 to 3456 cells). Pairs cs{ne} -> jittered Voronoi, with the target about 1.5 times
finer, at three levels. Learned maps are trained exactly as in design2.py."""
import time, copy
import numpy as np
from remap_core import *
from common import *
from mlp import MLP
import design2 as D

t0 = time.time()
quad = Quadrature(2 ** 23)
M, _, _ = build_meshes(quad)
tr_fields = field_set(quad, 24, 7)
cands, data = [], []
for a, b in TRAIN_PAIRS:
    P = Pair(M[a], M[b]); c = D.Cand(M[a], M[b]); c.q, _ = c.r1_targets(P)
    cands.append(c); data.append(D.field_data(P, M[a], M[b], tr_fields))
allF = np.concatenate([c.F for c in cands])
netA = MLP([7, 64, 64, 1], seed=0); netA.set_scaling(allF); D.train(cands, netA, "ce", 150, 2e-3)
netB = copy.deepcopy(netA); D.train(cands, netB, "field", 150, 5e-4, data)
for c in cands:
    c.pA = c.seg_softmax(netA.forward(c.F)[:, 0])
netC = MLP([7, 64, 64, 1], seed=3); netC.set_scaling(allF); netC.W[-1] *= 0.01
D.train(cands, netC, "signed", 150, 5e-4, data)
print(f"trained {time.time()-t0:.0f}s", flush=True)

fields = {k: TEST_FIELDS[k](quad.p) for k in ("Y2_2", "bell")}
rows = []
for ne, nj in ((12, 1300), (24, 5200), (48, 20800)):
    s, t = Mesh(cubed(ne), quad), Mesh(jittered(nj, 11 + ne), quad)
    P = Pair(s, t); c = D.Cand(s, t)
    pA = c.seg_softmax(netA.forward(c.F)[:, 0])
    RB = c.matrix(c.project(c.sinkhorn(c.seg_softmax(netB.forward(c.F)[:, 0]))[0]))
    RC = c.matrix(c.project(pA + 0.1 * netC.forward(c.F)[:, 0]))
    keep = pA > 0.01
    def bnd(x):
        return (np.minimum.reduceat(np.where(keep, x[c.s], np.inf), c.indptr[:-1]),
                np.maximum.reduceat(np.where(keep, x[c.s], -np.inf), c.indptr[:-1]))
    h = np.sqrt(4 * np.pi / s.n)
    for fn, f in fields.items():
        x, ref = s.averages(f), t.averages(f)
        mass = np.dot(P.as_, x)
        out = {"R1": P.R1 @ x, "R2": P.R2 @ x, "R2+CAAS": caas(P.R2 @ x, *P.bounds(x), P.at, mass),
               "B learned": RB @ x, "C+CAAS": caas(RC @ x, *bnd(x), P.at, mass)}
        for m, y in out.items():
            rows.append((fn, m, s.n, h, metrics(y, ref, P.at, x, P.as_)["L2"]))
    print(f"level {s.n} -> {t.n} done {time.time()-t0:.0f}s", flush=True)

print("\nL2 error and observed order between levels")
for fn in fields:
    for m in ("R1", "R2", "R2+CAAS", "B learned", "C+CAAS"):
        r = [x for x in rows if x[0] == fn and x[1] == m]
        e = [x[4] for x in r]; hh = [x[3] for x in r]
        orders = [np.log(e[i] / e[i + 1]) / np.log(hh[i] / hh[i + 1]) for i in range(len(e) - 1)]
        print(f"  {fn:5s} {m:10s} " + "  ".join(f"{v:.3e}" for v in e) + "   order " + "  ".join(f"{o:.2f}" for o in orders))
print(f"total {time.time()-t0:.0f}s")
