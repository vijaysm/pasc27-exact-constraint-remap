"""Design 1: classical second order map R2, with a learned limiter.

For every target cell where R2 x leaves the strict local bounds (min and max of the
overlapping source values), a small classifier picks how far the bounds may relax:
  0 strict local bounds, 1 extended bounds (overlapping sources plus their neighbors),
  2 global source bounds.
CAAS then clips to the chosen bounds and restores the global integral exactly.
Guarantees kept for every output: exact conservation (to roundoff) and no new
global extrema, whatever the network predicts.
"""
import sys, time, json
import numpy as np
from remap_core import *
from common import *
from mlp import MLP

EPS = 1e-12


def prep(P, x):
    lo, hi = P.bounds(x)
    loE, hiE = P.bounds(x, extended=True)
    y1, y2 = P.R1 @ x, P.R2 @ x
    g = np.hypot(P.G1 @ x, P.G2 @ x)
    gs = P.R1 @ (g * np.sqrt(P.as_))                     # area weighted |grad| * h near the target cell
    gmin, gmax = x.min(), x.max()
    return dict(lo=lo, hi=hi, loE=loE, hiE=hiE, y1=y1, y2=y2, gs=gs, gmin=gmin, gmax=gmax)


def features(P, d):
    y2, lo, hi, loE, hiE = d["y2"], d["lo"], d["hi"], d["loE"], d["hiE"]
    G = d["gmax"] - d["gmin"] + EPS
    flag = (y2 > hi) | (y2 < lo)
    s = np.where(y2 > hi, 1.0, -1.0)
    w = hi - lo + 1e-6 * G
    wE = hiE - loE + 1e-6 * G
    viol = np.maximum(y2 - hi, lo - y2)
    violE = np.maximum(0, np.maximum(y2 - hiE, loE - y2))
    # distance from the violated bound to the global bound, relative to local width
    room = np.where(s > 0, d["gmax"] - hi, lo - d["gmin"])
    F = np.stack([viol / w, violE / wE, w / G, wE / w, s * (y2 - d["y1"]) / w,
                  d["gs"] / w, room / w, np.log(P.at / (P.R1 @ P.as_))], 1)
    F = np.sign(F) * np.log1p(np.abs(F))                  # tame heavy tails
    return F, flag


def option_bounds(d, opt):
    lo = np.where(opt == 0, d["lo"], np.where(opt == 1, d["loE"], d["gmin"]))
    hi = np.where(opt == 0, d["hi"], np.where(opt == 1, d["hiE"], d["gmax"]))
    return lo, hi


def labels(d, ref):
    errs = []
    for o in range(3):
        lo, hi = option_bounds(d, np.full(len(ref), o))
        errs.append(np.abs(np.clip(d["y2"], lo, hi) - ref))
    E = np.stack(errs, 1)
    # prefer the stricter option unless a looser one is clearly better (1 percent)
    best = np.argmin(E + 1e-2 * np.abs(E).max(1, keepdims=True) * np.arange(3), 1)
    return best


def limited(P, x, d, opt):
    lo, hi = option_bounds(d, opt)
    return caas(d["y2"], lo, hi, P.at, np.dot(P.as_, x))


def methods(P, x, ref, net):
    d = prep(P, x)
    F, flag = features(P, d)
    out = {"R1": d["y1"], "R2": d["y2"]}
    for name, o in (("R2+CAAS strict", 0), ("R2+CAAS extended", 1), ("R2+CAAS global", 2)):
        out[name] = limited(P, x, d, np.full(P.tgt.n, o))
    opt = np.zeros(P.tgt.n, int)
    if flag.any():
        opt[flag] = np.argmax(net.forward(F[flag]), 1)
    out["R2+learned limiter"] = limited(P, x, d, opt)
    orc = np.where(flag, labels(d, ref), 0)
    out["R2+oracle limiter"] = limited(P, x, d, orc)
    return out, flag.mean()


def main():
    t0 = time.time()
    quad = Quadrature(2 ** 22)
    M, train_names, test_names = build_meshes(quad)
    print(f"meshes built {time.time()-t0:.1f}s", flush=True)
    train_fields = field_set(quad, 40, 7)
    Xs, Ys = [], []
    for a, b in TRAIN_PAIRS:
        P = Pair(M[a], M[b])
        for f in train_fields:
            x, ref = M[a].averages(f), M[b].averages(f)
            d = prep(P, x)
            F, flag = features(P, d)
            Xs.append(F[flag]); Ys.append(labels(d, ref)[flag])
    X, Y = np.concatenate(Xs), np.concatenate(Ys)
    print("training cells", len(Y), "label shares", np.bincount(Y, minlength=3) / len(Y), flush=True)
    net = MLP([X.shape[1], 32, 32, 3], seed=0)
    net.set_scaling(X)
    rng = np.random.default_rng(0)
    cw = len(Y) / (3 * np.maximum(np.bincount(Y, minlength=3), 1))  # class balance
    for ep in range(60):
        idx = rng.permutation(len(Y))
        for i in range(0, len(Y), 512):
            b = idx[i:i + 512]
            z = net.forward(X[b]); z -= z.max(1, keepdims=True)
            p = np.exp(z); p /= p.sum(1, keepdims=True)
            oh = np.eye(3)[Y[b]]
            net.backward((p - oh) * cw[Y[b], None] / len(b), lr=2e-3, wd=1e-4)
    z = net.forward(X)
    print("train accuracy", np.mean(np.argmax(z, 1) == Y), flush=True)

    test_fields = {k: f(quad.p) for k, f in TEST_FIELDS.items()}
    rand = field_set(quad, 20, 99)
    results = {}
    for a, b in TEST_PAIRS:
        P = Pair(M[a], M[b])
        key = f"{a}->{b}"
        results[key] = {}
        accs = []
        for fname, f in list(test_fields.items()) + [(f"rand{i}", r) for i, r in enumerate(rand)]:
            x, ref = M[a].averages(f), M[b].averages(f)
            out, frac = methods(P, x, ref, net)
            d = prep(P, x); F, flag = features(P, d)
            if flag.any():
                accs.append(np.mean(np.argmax(net.forward(F[flag]), 1) == labels(d, ref)[flag]))
            results[key][fname] = {m: metrics(y, ref, P.at, x, P.as_) for m, y in out.items()}
            results[key][fname]["flagged_fraction"] = frac
        results[key]["test_accuracy"] = float(np.mean(accs))
    json.dump(results, open("results_design1.json", "w"), indent=1, default=float)

    # summary
    mnames = ["R1", "R2", "R2+CAAS strict", "R2+CAAS extended", "R2+CAAS global",
              "R2+learned limiter", "R2+oracle limiter"]
    print("\nmean over the 4 unseen test pairs (L1 / L2 / Linf, normalized; max overshoot+undershoot)")
    groups = {k: [k] for k in TEST_FIELDS} | {"random(20)": [f"rand{i}" for i in range(20)]}
    for g, fl in groups.items():
        print(f"\n[{g}]")
        for m in mnames:
            vals = np.array([[results[p][f][m][k] for k in ("L1", "L2", "Linf")] for p in results for f in fl])
            ex = max(results[p][f][m]["overshoot"] + results[p][f][m]["undershoot"] for p in results for f in fl)
            cons = max(results[p][f][m]["cons"] for p in results for f in fl)
            print(f"  {m:22s} {vals[:,0].mean():.3e} {vals[:,1].mean():.3e} {vals[:,2].mean():.3e}  extrema {ex:.1e}  cons {cons:.1e}")
    print("\ntest classifier accuracy per pair:", {p: round(results[p]["test_accuracy"], 3) for p in results})
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
