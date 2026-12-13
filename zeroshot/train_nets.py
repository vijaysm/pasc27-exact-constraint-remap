"""Train the Design 1 limiters (five seeds) and the Design 2 networks A, B, C (one seed per call)
exactly as in neural-remap-experiments/seeds_d1.py and seeds_d2.py (same training meshes, fields,
schedules and seeding), and save the trained networks. Nothing about training changes in v3;
only the evaluation moves to the unstructured Testbed B mesh pair.

Usage: python3 train_nets.py d1            # five seeds, about a minute
       python3 train_nets.py d2 <seed>     # one seed, a few minutes
"""
import sys, os, time, copy, inspect, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "testbed_a", "prototype"))
import numpy as np
from remap_core import *
from common import *
from mlp import MLP

t0 = time.time()
quad = Quadrature(2 ** 22)
M, _, _ = build_meshes(quad)

if sys.argv[1] == "d1":
    import design1 as D1

    def train_net(X, Y, seed):                                  # identical to seeds_d1.train_net
        net = MLP([X.shape[1], 32, 32, 3], seed=seed); net.set_scaling(X)
        rng = np.random.default_rng(seed)
        cw = len(Y) / (3 * np.maximum(np.bincount(Y, minlength=3), 1))
        for ep in range(60):
            idx = rng.permutation(len(Y))
            for i in range(0, len(Y), 512):
                b = idx[i:i + 512]
                z = net.forward(X[b]); z -= z.max(1, keepdims=True)
                p = np.exp(z); p /= p.sum(1, keepdims=True)
                net.backward((p - np.eye(3)[Y[b]]) * cw[Y[b], None] / len(b), lr=2e-3, wd=1e-4)
        return net

    Xs, Ys = [], []
    for a, b in TRAIN_PAIRS:
        P = Pair(M[a], M[b])
        for f in field_set(quad, 40, 7):
            x, ref = M[a].averages(f), M[b].averages(f)
            d = D1.prep(P, x); F, flag = D1.features(P, d)
            Xs.append(F[flag]); Ys.append(D1.labels(d, ref)[flag])
    X, Y = np.concatenate(Xs), np.concatenate(Ys)
    nets = {s: train_net(X, Y, s) for s in range(5)}
    for s, n in nets.items():
        print(f"d1 seed {s} train accuracy {np.mean(np.argmax(n.forward(X), 1) == Y):.4f}", flush=True)
        n.cache = None
    pickle.dump(nets, open(os.path.join(HERE, "nets", "d1_nets.pkl"), "wb"))
else:
    import design2 as D
    seed = int(sys.argv[2])
    src = inspect.getsource(D.train).replace("np.random.default_rng(1)", f"np.random.default_rng({1+seed})")
    exec(src, D.__dict__)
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
    for n in (netA, netB, netC):
        n.cache = None
    pickle.dump({"A": netA, "B": netB, "C": netC}, open(os.path.join(HERE, "nets", f"d2_nets_s{seed}.pkl"), "wb"))
print(f"done {time.time()-t0:.0f}s", flush=True)
