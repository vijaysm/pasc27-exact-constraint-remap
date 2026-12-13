"""Measures max_i sum_j |w_ij| and the stencil radius (max candidate distance / h) of the final Design 2G
weights (after the exact projection), for every saved network and for the G0 prior, on the 4 unseen test
pairs and the 3 refinement levels. Supports the bounded weight hypothesis of the order argument.
Usage: python3 weight_norms.py  (writes weight_norms.json next to this file)."""
import sys, os, json, numpy as np, torch
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
import design2g as G
from design2g import Graph, GNN, weights, row_project, normalize, Quadrature, Mesh, cubed, jittered
from common import build_meshes, TRAIN_PAIRS, TEST_PAIRS
torch.set_num_threads(4)

def stats(g, w):
    w2, _ = g.exact(w)
    l1 = np.add.reduceat(np.abs(w2), g.indptr[:-1])
    ct = normalize(g._ct); cs = normalize(g._cs)
    d = np.linalg.norm(cs[g.s] - ct[g.r], axis=1); h = np.maximum(np.sqrt(g.at)[g.r], np.sqrt(g.as_)[g.s])
    used = np.abs(w2) > 1e-12
    return dict(max_l1=float(l1.max()), mean_l1=float(l1.mean()), max_radius_over_h=float((d[used] / h[used]).max()))

out = {}
quad = Quadrature(2 ** 22); M, _, _ = build_meshes(quad)
for order in (2, 3):
    tr = [Graph(M[a], M[b], order=order) for a, b in TRAIN_PAIRS]
    allF = torch.as_tensor(np.concatenate([g.F for g in tr]))
    mu, sd = allF.mean(0), allF.std(0) + 1e-8
    nets = {}
    for s in (0, 1, 2):
        n = GNN(); n.mu, n.sd = mu, sd; n.load_state_dict(torch.load(os.path.join(D, f"net_o{order}_s{s}.pt"))); nets[s] = n
    cases = [(f"{a}->{b}", M[a], M[b]) for a, b in TEST_PAIRS]
    q23 = None
    for kind in ("test", "conv"):
        if kind == "conv":
            q23 = q23 or Quadrature(2 ** 23)
            cases = [(f"cs{6*ne*ne}->jit{nj}", Mesh(cubed(ne), q23), Mesh(jittered(nj, 11 + ne), q23)) for ne, nj in ((12, 1300), (24, 5200), (48, 20800))]
        for key, src, tgt in cases:
            g = Graph(src, tgt, order=order); g._cs, g._ct = src.centroid, tgt.centroid; T = g.torch()
            rec = {}
            p0 = torch.as_tensor(g.prior); p0 = p0 / torch.zeros(g.nt).index_add(0, T["r"], p0)[T["r"]]
            rec["G0"] = stats(g, row_project(p0, T).numpy())
            for s, n in nets.items():
                with torch.no_grad(): rec[f"s{s}"] = stats(g, weights(n, T).numpy())
            out[f"o{order} {key}"] = rec
            print(order, key, {k: (round(v['max_l1'], 2), round(v['max_radius_over_h'], 2)) for k, v in rec.items()}, flush=True)
json.dump(out, open(os.path.join(D, "weight_norms.json"), "w"), indent=1)
