"""E2 for Design 2: retrain 2A, 2B, 2C with seed k (netA init k, netC init k+3, shuffle rng 1+k),
same data and schedule as design2.py; seed 0 reproduces design2.py. Evaluates the 4 unseen pairs
and saves the learned and exact matrices of the jit2500 <-> vr4000 pair for the round trip study (E7)."""
import os, sys, time, json, copy, inspect
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prototype"))
import numpy as np, scipy.sparse as sp
from remap_core import *
from common import *
from mlp import MLP
import design2 as D

seed = int(sys.argv[1])
src = inspect.getsource(D.train).replace("np.random.default_rng(1)", f"np.random.default_rng({1+seed})")
exec(src, D.__dict__)          # D.train now shuffles with rng 1+seed; nothing else changes

t0 = time.time()
quad = Quadrature(2 ** 22)
M, _, _ = build_meshes(quad)
tr = field_set(quad, 24, 7)
cands, data = [], []
for a, b in TRAIN_PAIRS:
    P = Pair(M[a], M[b]); c = D.Cand(M[a], M[b]); c.q, _ = c.r1_targets(P)
    cands.append(c); data.append(D.field_data(P, M[a], M[b], tr))
allF = np.concatenate([c.F for c in cands])
netA = MLP([7, 64, 64, 1], seed=seed); netA.set_scaling(allF); D.train(cands, netA, "ce", 150, 2e-3)
netB = copy.deepcopy(netA); D.train(cands, netB, "field", 150, 5e-4, data)
for c in cands: c.pA = c.seg_softmax(netA.forward(c.F)[:, 0])
netC = MLP([7, 64, 64, 1], seed=seed + 3); netC.set_scaling(allF); netC.W[-1] *= 0.01
D.train(cands, netC, "signed", 150, 5e-4, data)
print(f"seed {seed} trained {time.time()-t0:.0f}s", flush=True)

tf = {k: f(quad.p) for k, f in TEST_FIELDS.items()}
rand = field_set(quad, 20, 99)
allf = list(tf.items()) + [(f"rand{i}", r) for i, r in enumerate(rand)]
res, diag = {}, {}
for a, b in TEST_PAIRS:
    key = f"{a}->{b}"; P = Pair(M[a], M[b]); c = D.Cand(M[a], M[b])
    pA = c.seg_softmax(netA.forward(c.F)[:, 0])
    wA, eA, _ = c.sinkhorn(pA); wB, eB, _ = c.sinkhorn(c.seg_softmax(netB.forward(c.F)[:, 0]))
    wA, wB = c.project(wA), c.project(wB)
    wC = c.project(pA + 0.1 * netC.forward(c.F)[:, 0])
    RA, RB, RC = c.matrix(wA), c.matrix(wB), c.matrix(wC)
    keep = pA > 0.01
    bnd = lambda x: (np.minimum.reduceat(np.where(keep, x[c.s], np.inf), c.indptr[:-1]),
                     np.maximum.reduceat(np.where(keep, x[c.s], -np.inf), c.indptr[:-1]))
    diag[key] = dict(minA=float(wA.min()), minB=float(wB.min()), sinkA=float(eA), sinkB=float(eB))
    if key in ("jit2500->vr4000", "vr4000->jit2500"):
        tag = key.replace("->", "_")
        for nm, R in (("R1", P.R1), ("R2", P.R2), ("A", RA), ("B", RB), ("C", RC)):
            sp.save_npz(f"maps/{tag}_{nm}_s{seed}.npz", sp.csr_matrix(R))
        np.save(f"maps/{tag}_as.npy", P.as_); np.save(f"maps/{tag}_at.npy", P.at)
    res[key] = {}
    for fn, f in allf:
        x, ref = M[a].averages(f), M[b].averages(f); mass = np.dot(P.as_, x)
        yC = RC @ x
        lo, hi = bnd(x); lo_C, hi_C = lo.copy(), hi.copy()
        feas = bool(np.dot(P.at, lo) <= mass + 1e-14 * abs(mass) and mass <= np.dot(P.at, hi) + 1e-14 * abs(mass))
        out = {"R1": P.R1 @ x, "R2+CAAS strict": caas(P.R2 @ x, *P.bounds(x), P.at, mass),
               "A": RA @ x, "B": RB @ x, "C+CAAS": caas(yC, lo, hi, P.at, mass)}
        res[key][fn] = {m: metrics(y, ref, P.at, x, P.as_) for m, y in out.items()}
        res[key][fn]["C_feasible"] = feas
json.dump({"results": res, "diag": diag}, open(f"results_seeds_d2_s{seed}.json", "w"), default=float)
print(f"seed {seed} done {time.time()-t0:.0f}s", flush=True)
