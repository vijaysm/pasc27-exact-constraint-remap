"""Structured P2 with a sparse LU (replaces the unpreconditioned CG prototype in the timing table)."""
import json, time, numpy as np, ops
from hoproj import HOStructured, HOStructuredLU
TM = json.load(open("results_timing.json"))
for k in [0, 1, 2, 3]:
    ns_, nt_ = 32 * 2 ** k, 72 * 2 ** k
    src = ops.gauss_grid(ns_, 2 * ns_); tgt = ops.gauss_grid(nt_, 2 * nt_, (1 / 3) * ops.TWO_PI / (2 * nt_))
    T = ops.Transfer(src, tgt); t0 = time.perf_counter(); H = HOStructuredLU(src, tgt); setup = time.perf_counter() - t0
    X = np.random.default_rng(0).normal(size=(3, ns_, 2 * ns_)); Z = np.stack([T.fv2(c) for c in X])
    Y = [H.project(Z[c], X[c]) for c in range(3)]
    res = max(float(np.abs(H.A2(Y[c]) - X[c]).max()) for c in range(3))
    if k <= 1:
        Yc = HOStructured(src, tgt).project(Z[0], X[0]); diff = float(np.abs(Yc - Y[0]).max())
    else:
        diff = None
    ts = []
    for _ in range([20, 10, 5, 3][k]):
        t = time.perf_counter(); [H.project(Z[c], X[c]) for c in range(3)]; ts.append(time.perf_counter() - t)
    TM["structured"][str(k)]["P2_cg"] = TM["structured"][str(k)]["P2"]
    TM["structured"][str(k)]["P2"] = float(np.median(ts)); TM["structured"][str(k)]["P2_setup"] = setup
    print(k, f"P2 LU {1e3*np.median(ts):.2f} ms (CG {1e3*TM['structured'][str(k)]['P2_cg']:.1f}), setup {setup:.1f}s, A2 residual {res:.1e}, |LU-CG| {diff}", flush=True)
json.dump(TM, open("results_timing.json", "w"), indent=1)
