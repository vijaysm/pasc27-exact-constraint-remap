"""E2 for Design 1: retrain the learned limiter with five seeds (network init and shuffle order),
same training data as design1.py, evaluate on the four unseen test pairs. Seed 0 reproduces design1.py."""
import os, sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prototype"))
import numpy as np
from remap_core import *
from common import *
from mlp import MLP
import design1 as D1

SEEDS = [0, 1, 2, 3, 4]

def train_net(X, Y, seed):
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

t0 = time.time()
quad = Quadrature(2 ** 22)
M, _, _ = build_meshes(quad)
Xs, Ys = [], []
for a, b in TRAIN_PAIRS:
    P = Pair(M[a], M[b])
    for f in field_set(quad, 40, 7):
        x, ref = M[a].averages(f), M[b].averages(f)
        d = D1.prep(P, x); F, flag = D1.features(P, d)
        Xs.append(F[flag]); Ys.append(D1.labels(d, ref)[flag])
X, Y = np.concatenate(Xs), np.concatenate(Ys)
nets = {s: train_net(X, Y, s) for s in SEEDS}
print(f"trained {time.time()-t0:.0f}s", flush=True)

tf = {k: f(quad.p) for k, f in TEST_FIELDS.items()}
rand = field_set(quad, 20, 99)
allf = list(tf.items()) + [(f"rand{i}", r) for i, r in enumerate(rand)]
res = {}
for a, b in TEST_PAIRS:
    P = Pair(M[a], M[b]); key = f"{a}->{b}"; res[key] = {}
    for fn, f in allf:
        x, ref = M[a].averages(f), M[b].averages(f)
        d = D1.prep(P, x); F, flag = D1.features(P, d)
        r = {}
        for name, o in (("strict", 0), ("extended", 1), ("global", 2)):
            r[name] = metrics(D1.limited(P, x, d, np.full(P.tgt.n, o)), ref, P.at, x, P.as_)
        r["oracle"] = metrics(D1.limited(P, x, d, np.where(flag, D1.labels(d, ref), 0)), ref, P.at, x, P.as_)
        for s, net in nets.items():
            opt = np.zeros(P.tgt.n, int)
            if flag.any(): opt[flag] = np.argmax(net.forward(F[flag]), 1)
            r[f"learned_s{s}"] = metrics(D1.limited(P, x, d, opt), ref, P.at, x, P.as_)
        res[key][fn] = r
json.dump(res, open("results_seeds_d1.json", "w"), default=float)

groups = {k: [k] for k in TEST_FIELDS} | {"random(20)": [f"rand{i}" for i in range(20)]}
print("\nmean L2 over 4 test pairs; learned limiter per seed; ratio to extended bounds")
for g, fl in groups.items():
    L2 = lambda m: np.mean([res[p][f][m]["L2"] for p in res for f in fl])
    ext = L2("extended")
    per = [L2(f"learned_s{s}") for s in SEEDS]
    print(f"[{g:10s}] strict {L2('strict'):.4e} ext {ext:.4e} glob {L2('global'):.4e} oracle {L2('oracle'):.4e} | learned "
          + " ".join(f"{v:.4e}" for v in per) + f" | ratio mean {np.mean(per)/ext:.4f} min {min(per)/ext:.4f} max {max(per)/ext:.4f}"
          + f" | max extrema {max(res[p][f][f'learned_s{s}']['overshoot']+res[p][f][f'learned_s{s}']['undershoot'] for p in res for f in fl for s in SEEDS):.1e}"
          + f" cons {max(res[p][f][f'learned_s{s}']['cons'] for p in res for f in fl for s in SEEDS):.1e}", flush=True)
print(f"total {time.time()-t0:.0f}s")
