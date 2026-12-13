"""Design 2G: a graph network that outputs remap weights from mesh geometry alone, trained on
several sphere mesh families and applied without retraining to unseen families and resolutions.

Pipeline (no field enters the network, so the map is linear in the field and is cached as one
sparse matrix per mesh pair):
  geometry graph (target to source candidates within 1.5 (h_t + h_s), plus coverage edges)
  -> message passing network (rotation invariant edge features, vector messages in each target
     tangent plane, so that the network sees the direction of its neighbours)
  -> softmax per target cell (positive start, rows sum to 1)
  -> row projection: minimum norm change so that every row reproduces constants and both
     tangent linear functions about the target centroid exactly (second order consistency);
     differentiable, used in training
  -> global exact projection (lsqr): the same row constraints plus conservation a_t^T R = a_s^T
  -> optional CAAS with bounds over the inner candidates (radius h_t + h_s).
Baseline G0 applies the same exact layers to a fixed inverse distance prior, with no learning,
so that G - G0 isolates what learning adds.

Reads the unmodified prototype in /mnt/project-files/neural-remap-prototype (meshes, quadrature,
first and second order maps, CAAS, fields, metrics). Writes only into this folder.
Usage: python3 design2g.py SEED [EPOCHS]
"""
import sys, os, time, json
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/mnt/project-files/neural-remap-prototype")
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree
import torch, torch.nn as nn
from remap_core import *
from common import build_meshes, TRAIN_PAIRS, TEST_PAIRS, field_set

torch.set_default_dtype(torch.float64)


class Graph:
    def __init__(self, src, tgt, c=1.5, c_inner=1.0):
        Cs, Ct = src.centroid, tgt.centroid
        cs, ct = normalize(Cs), normalize(Ct)
        hs, ht = np.sqrt(src.area), np.sqrt(tgt.area)
        ts = cKDTree(cs)
        hs_near = hs[ts.query(ct)[1]]
        lists = ts.query_ball_point(ct, c * (ht + hs_near))
        r = np.concatenate([np.full(len(l), i) for i, l in enumerate(lists)])
        s = np.concatenate([np.asarray(l, int) for l in lists])
        nt_of_s = cKDTree(ct).query(cs)[1]
        r = np.concatenate([r, nt_of_s]); s = np.concatenate([s, np.arange(src.n)])
        key = np.unique(r.astype(np.int64) * src.n + s)
        self.r, self.s = (key // src.n).astype(int), (key % src.n).astype(int)
        self.nt, self.ns = tgt.n, src.n
        self.indptr = np.searchsorted(self.r, np.arange(tgt.n + 1))
        D = Cs[self.s] - Ct[self.r]
        u1 = np.einsum("ij,ij->i", D, tgt.e1[self.r]); u2 = np.einsum("ij,ij->i", D, tgt.e2[self.r])
        h_t, h_s = ht[self.r], hs[self.s]
        self.v = np.stack([np.ones_like(u1), u1 / h_t, u2 / h_t], 1)        # row constraint vectors
        d = np.linalg.norm(cs[self.s] - ct[self.r], axis=1)
        dmin_t = np.minimum.reduceat(d, self.indptr[:-1])
        d_s_nt = np.linalg.norm(cs - ct[nt_of_s], axis=1)
        ncand = np.diff(self.indptr)
        self.F = np.stack([d / h_t, d / h_s, np.log(src.area[self.s] / tgt.area[self.r]),
                           d / (dmin_t[self.r] + 1e-3 * h_t), d / (d_s_nt[self.s] + 1e-3 * h_s),
                           d / (h_t + h_s), np.log(ncand[self.r])], 1)
        un = np.sqrt(u1 ** 2 + u2 ** 2) + 1e-12 * h_t
        self.U = np.stack([u1 / un, u2 / un], 1)
        self.inner = d < c_inner * (h_t + hs_near[self.r])
        self.prior = 1.0 / (d / h_t + 0.1)                                    # G0 prior
        self.at, self.as_ = tgt.area, src.area
        self.T = None

    def torch(self):
        if self.T is None:
            t = lambda a: torch.as_tensor(a)
            self.T = dict(F=t(self.F), U=t(self.U), v=t(self.v), r=t(self.r), s=t(self.s),
                          at=t(self.at), as_=t(self.as_), nt=self.nt, ns=self.ns)
        return self.T

    def matrix(self, w):
        return sp.csr_matrix((w, (self.r, self.s)), shape=(self.nt, self.ns))

    def recall(self, P):
        q = np.asarray(P.R1.tocsr()[self.r, self.s]).ravel()
        qi = np.where(self.inner, q, 0.0)
        return float(np.sum(self.at * np.add.reduceat(q, self.indptr[:-1])) / self.at.sum()), \
               float(np.sum(self.at * np.add.reduceat(qi, self.indptr[:-1])) / self.at.sum())

    def exact(self, w):
        """Global minimum norm projection: rows reproduce constants and tangent linears, and
        a_t^T R = a_s^T, to solver tolerance."""
        E = len(w); idx = np.arange(E)
        blocks = [sp.csr_matrix((self.v[:, k], (self.r, idx)), shape=(self.nt, E)) for k in range(3)]
        blocks.append(sp.csr_matrix((self.at[self.r], (self.s, idx)), shape=(self.ns, E)))
        C = sp.vstack(blocks).tocsr()
        b = np.concatenate([np.ones(self.nt), np.zeros(2 * self.nt), self.as_])
        dw = lsqr(C, b - C @ w, atol=1e-15, btol=1e-15, iter_lim=20000)[0]
        w2 = w + dw
        res = C @ w2 - b
        return w2, dict(row_const=float(np.abs(res[:self.nt]).max()),
                        row_linear=float(np.abs(res[self.nt:3 * self.nt]).max()),
                        cons=float(np.max(np.abs(res[3 * self.nt:]) / self.as_)))

    def inner_bounds(self, x):
        lo = np.minimum.reduceat(np.where(self.inner, x[self.s], np.inf), self.indptr[:-1])
        hi = np.maximum.reduceat(np.where(self.inner, x[self.s], -np.inf), self.indptr[:-1])
        return lo, hi


def seg_softmax(z, r, nt):
    zmax = torch.full((nt,), -1e300).scatter_reduce(0, r, z, "amax", include_self=True)
    e = torch.exp(z - zmax[r])
    return e / torch.zeros(nt).index_add(0, r, e)[r]


def row_project(p, T):
    v, r, nt = T["v"], T["r"], T["nt"]
    M = torch.zeros(nt, 3, 3).index_add(0, r, v[:, :, None] * v[:, None, :])
    res = torch.tensor([1.0, 0.0, 0.0])[None, :] - torch.zeros(nt, 3).index_add(0, r, p[:, None] * v)
    lam = torch.linalg.solve(M + 1e-12 * torch.eye(3), res[:, :, None])[:, :, 0]
    return p + (v * lam[r]).sum(1)


def mean_scatter(h, idx, n):
    tot = torch.zeros(n, *h.shape[1:]).index_add(0, idx, h)
    cnt = torch.zeros(n).index_add(0, idx, torch.ones(len(idx)))
    return tot / cnt.clamp(min=1).view(-1, *([1] * (h.dim() - 1)))


class GNN(nn.Module):
    def __init__(self, fin=7, W=48, L=3):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(fin, W), nn.Tanh(), nn.Linear(W, W))
        self.upd = nn.ModuleList([nn.Sequential(nn.Linear(4 * W, W), nn.Tanh(), nn.Linear(W, W)) for _ in range(L)])
        self.ln = nn.ModuleList([nn.LayerNorm(W) for _ in range(L)])
        self.dec = nn.Sequential(nn.Linear(W, W), nn.Tanh(), nn.Linear(W, 1))
        self.mu = None

    def forward(self, T):
        F, U, r, s, nt, ns = T["F"], T["U"], T["r"], T["s"], T["nt"], T["ns"]
        h = self.enc((F - self.mu) / self.sd)
        for upd, ln in zip(self.upd, self.ln):
            t = mean_scatter(h, r, nt)
            so = mean_scatter(h, s, ns)
            m = mean_scatter(h[:, :, None] * U[:, None, :], r, nt)        # vector message per target
            q = (m[r] * U[:, None, :]).sum(-1)                                # rotation invariant
            h = ln(h + upd(torch.cat([h, t[r], so[s], q], 1)))
        return self.dec(h)[:, 0]


def weights(net, T):
    return row_project(seg_softmax(net(T), T["r"], T["nt"]), T)


def main():
    seed = int(sys.argv[1]); epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    lam_neg = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    tag = f"s{seed}" + (f"_neg{lam_neg:g}" if lam_neg > 0 else "")
    torch.manual_seed(seed); torch.set_num_threads(2)
    t0 = time.time()
    quad = Quadrature(2 ** 22)
    M, _, _ = build_meshes(quad)
    tr = field_set(quad, 24, 7)
    graphs, data = [], []
    for a, b in TRAIN_PAIRS:
        g = Graph(M[a], M[b]); T = g.torch()
        X = torch.as_tensor(np.stack([M[a].averages(f) for f in tr], 1))
        REF = torch.as_tensor(np.stack([M[b].averages(f) for f in tr], 1))
        graphs.append(g); data.append((X, REF))
    print(f"[{tag}] train graphs ready {time.time()-t0:.0f}s, edges per target "
          f"{np.mean([len(g.r)/g.nt for g in graphs]):.1f}", flush=True)
    net = GNN()
    allF = torch.as_tensor(np.concatenate([g.F for g in graphs]))
    net.mu, net.sd = allF.mean(0), allF.std(0) + 1e-8
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(graphs))
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        tot = 0.0
        for i in rng.permutation(len(graphs)):
            T = graphs[i].torch(); X, REF = data[i]
            w = weights(net, T)
            Y = torch.zeros(T["nt"], X.shape[1]).index_add(0, T["r"], w[:, None] * X[T["s"]])
            at = T["at"][:, None]
            loss = ((at * (Y - REF) ** 2).sum(0) / (at * REF ** 2).sum(0)).mean()
            col = torch.zeros(T["ns"]).index_add(0, T["s"], T["at"][T["r"]] * w)
            pen = ((col - T["as_"]) / T["as_"]).pow(2).mean()
            negp = torch.relu(-w).pow(2).sum() / T["nt"]
            obj = loss + 1e-2 * pen + lam_neg * negp
            opt.zero_grad(); obj.backward(); opt.step(); sched.step()
            tot += loss.item()
        if ep % max(1, epochs // 10) == 0 or ep == epochs - 1:
            print(f"[{tag}] epoch {ep} field loss {tot/len(graphs):.3e} {time.time()-t0:.0f}s", flush=True)
    torch.save(net.state_dict(), os.path.join(OUT, f"net_{tag}.pt"))

    def build(g, learned):
        if learned:
            with torch.no_grad():
                w = weights(net, g.torch()).numpy()
        else:
            T = g.torch()
            w = row_project(torch.as_tensor(g.prior) / torch.zeros(g.nt).index_add(0, T["r"], torch.as_tensor(g.prior))[T["r"]], T).numpy()
        w2, res = g.exact(w)
        res.update(min_w=float(w2.min()), neg_frac=float(np.mean(w2 < -1e-14)),
                   proj_change=float(np.linalg.norm(w2 - w) / np.linalg.norm(w)))
        return g.matrix(w2), res

    def evaluate(P, g, fields):
        RG, dG = build(g, True); R0, d0 = build(g, False)
        out = {}
        for fn, f in fields.items():
            x, ref = P.src.averages(f), P.tgt.averages(f); mass = np.dot(P.as_, x)
            lo, hi = g.inner_bounds(x); loe, hie = P.bounds(x, extended=True)
            ys = {"R1": P.R1 @ x, "R2": P.R2 @ x, "R2+CAAS ext": caas(P.R2 @ x, loe, hie, P.at, mass),
                  "G0 prior+exact": R0 @ x, "G0+CAAS": caas(R0 @ x, lo, hi, P.at, mass),
                  "G learned+exact": RG @ x, "G+CAAS": caas(RG @ x, lo, hi, P.at, mass)}
            out[fn] = {m: metrics(y, ref, P.at, x, P.as_) for m, y in ys.items()}
        return out, dict(G=dG, G0=d0, recall=g.recall(P), edges=len(g.r) / g.nt)

    test_fields = {k: f(quad.p) for k, f in TEST_FIELDS.items()}
    for i, rf in enumerate(field_set(quad, 20, 99)):
        test_fields[f"rand{i}"] = rf
    res = {"test": {}, "diag": {}, "conv": {}, "conv_diag": {}}
    for a, b in TEST_PAIRS:
        key = f"{a}->{b}"; P = Pair(M[a], M[b]); g = Graph(M[a], M[b])
        res["test"][key], res["diag"][key] = evaluate(P, g, test_fields)
        print(f"[{tag}] {key} {res['diag'][key]}", flush=True)
    del M, quad
    quad = Quadrature(2 ** 23)
    cf = {k: TEST_FIELDS[k](quad.p) for k in ("Y2_2", "Y16_32", "bell")}
    for ne, nj in ((12, 1300), (24, 5200), (48, 20800)):
        s, t = Mesh(cubed(ne), quad), Mesh(jittered(nj, 11 + ne), quad)
        P = Pair(s, t); g = Graph(s, t); key = f"cs{6*ne*ne}->jit{nj}"
        res["conv"][key], res["conv_diag"][key] = evaluate(P, g, cf)
        res["conv"][key]["h_s"] = float(np.sqrt(4 * np.pi / s.n))
        print(f"[{tag}] conv {key} {res['conv_diag'][key]}", flush=True)
    json.dump(res, open(os.path.join(OUT, f"results_{tag}.json"), "w"), default=float)
    print(f"[{tag}] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
