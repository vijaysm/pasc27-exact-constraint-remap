"""E4 (with E2 seeds): refinement past the training sizes, as in convergence.py, adding CAAS with
extended and global bounds, the learned limiter of Design 1 and its oracle, all with seed k.
Design 2 nets use the seed scheme of seeds_d2.py; seed 0 reproduces convergence.py."""
import os, sys, time, json, copy, inspect
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prototype"))
import numpy as np
from remap_core import *
from common import *
from mlp import MLP
import design2 as D
import design1 as D1

seed = int(sys.argv[1])
exec(inspect.getsource(D.train).replace("np.random.default_rng(1)", f"np.random.default_rng({1+seed})"), D.__dict__)
t0 = time.time()
quad = Quadrature(2 ** 23)
M, _, _ = build_meshes(quad)
# Design 1 limiter, trained as in design1.py but on this quadrature
Xs, Ys = [], []
for a, b in TRAIN_PAIRS:
    P = Pair(M[a], M[b])
    for f in field_set(quad, 40, 7):
        x, ref = M[a].averages(f), M[b].averages(f)
        d = D1.prep(P, x); F, flag = D1.features(P, d)
        Xs.append(F[flag]); Ys.append(D1.labels(d, ref)[flag])
X, Y = np.concatenate(Xs), np.concatenate(Ys)
net1 = MLP([X.shape[1], 32, 32, 3], seed=seed); net1.set_scaling(X)
rng = np.random.default_rng(seed); cw = len(Y) / (3 * np.maximum(np.bincount(Y, minlength=3), 1))
for ep in range(60):
    idx = rng.permutation(len(Y))
    for i in range(0, len(Y), 512):
        bb = idx[i:i + 512]; z = net1.forward(X[bb]); z -= z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        net1.backward((p - np.eye(3)[Y[bb]]) * cw[Y[bb], None] / len(bb), lr=2e-3, wd=1e-4)
# Design 2 nets
tr = field_set(quad, 24, 7); cands, data = [], []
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

fields = {k: TEST_FIELDS[k](quad.p) for k in ("Y2_2", "Y16_32", "bell")}
rows = []
for ne, nj in ((12, 1300), (24, 5200), (48, 20800)):
    s, t = Mesh(cubed(ne), quad), Mesh(jittered(nj, 11 + ne), quad)
    P = Pair(s, t); c = D.Cand(s, t)
    pA = c.seg_softmax(netA.forward(c.F)[:, 0])
    RB = c.matrix(c.project(c.sinkhorn(c.seg_softmax(netB.forward(c.F)[:, 0]))[0]))
    RC = c.matrix(c.project(pA + 0.1 * netC.forward(c.F)[:, 0]))
    keep = pA > 0.01
    bnd = lambda x: (np.minimum.reduceat(np.where(keep, x[c.s], np.inf), c.indptr[:-1]),
                     np.maximum.reduceat(np.where(keep, x[c.s], -np.inf), c.indptr[:-1]))
    h = np.sqrt(4 * np.pi / s.n)
    for fn, f in fields.items():
        x, ref = s.averages(f), t.averages(f); mass = np.dot(P.as_, x)
        d = D1.prep(P, x); F, flag = D1.features(P, d)
        opt = np.zeros(t.n, int)
        if flag.any(): opt[flag] = np.argmax(net1.forward(F[flag]), 1)
        out = {"R1": P.R1 @ x, "R2": P.R2 @ x,
               "R2+CAAS strict": D1.limited(P, x, d, np.zeros(t.n, int)),
               "R2+CAAS extended": D1.limited(P, x, d, np.ones(t.n, int)),
               "R2+CAAS global": D1.limited(P, x, d, np.full(t.n, 2)),
               "R2+learned limiter": D1.limited(P, x, d, opt),
               "R2+oracle limiter": D1.limited(P, x, d, np.where(flag, D1.labels(d, ref), 0)),
               "B learned": RB @ x, "C+CAAS": caas(RC @ x, *bnd(x), P.at, mass)}
        for m, y in out.items():
            mt = metrics(y, ref, P.at, x, P.as_)
            rows.append(dict(field=fn, method=m, ns=s.n, nt=t.n, h=h, L2=mt["L2"], Linf=mt["Linf"],
                             ext=mt["overshoot"] + mt["undershoot"], cons=mt["cons"], flagged=float(flag.mean())))
    print(f"seed {seed} level {s.n}->{t.n} done {time.time()-t0:.0f}s", flush=True)
json.dump(rows, open(f"results_conv_s{seed}.json", "w"), default=float)
print(f"seed {seed} total {time.time()-t0:.0f}s")
