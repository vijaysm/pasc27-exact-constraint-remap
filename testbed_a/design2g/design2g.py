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
  -> global exact projection (sparse LU of the Schur complement): the same row constraints plus conservation a_t^T R = a_s^T
  -> optional CAAS with bounds over the inner candidates (radius h_t + h_s).
Baseline G0 applies the same exact layers to a fixed inverse distance prior, with no learning,
so that G - G0 isolates what learning adds.

Reads the unmodified prototype in ../prototype (meshes, quadrature,
first and second order maps, CAAS, fields, metrics). Writes only into this folder.
Usage: python3 design2g.py SEED EPOCHS ORDER   (ORDER 2: constants and linears; 3: also quadratics)
"""
import sys, os, time, json
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prototype"))
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree
import torch, torch.nn as nn
from remap_core import *
from common import build_meshes, TRAIN_PAIRS, TEST_PAIRS, field_set

torch.set_default_dtype(torch.float64)


def second_moments(mesh):
    """Sigma_j = mean over cell j of (p - C_j)(p - C_j)^T, from the shared quadrature (cell local,
    needs no intersection)."""
    p = mesh.quad.p; d = p - mesh.centroid[mesh.cell]; n = np.bincount(mesh.cell, minlength=mesh.n)
    S = np.zeros((mesh.n, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            S[:, a, b] = S[:, b, a] = np.bincount(mesh.cell, weights=d[:, a] * d[:, b], minlength=mesh.n) / n
    return S


class Graph:
    def __init__(self, src, tgt, c=1.5, c_inner=1.0, order=2):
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
        if order >= 3:   # quadratic reproduction needs at least 6 well spread candidates: add the 10 nearest
            knn = ts.query(ct, k=min(10, src.n))[1]
            r = np.concatenate([r, np.repeat(np.arange(tgt.n), knn.shape[1])]); s = np.concatenate([s, knn.ravel()])
        key = np.unique(r.astype(np.int64) * src.n + s)
        self.r, self.s = (key // src.n).astype(int), (key % src.n).astype(int)
        self.nt, self.ns = tgt.n, src.n
        self.indptr = np.searchsorted(self.r, np.arange(tgt.n + 1))
        D = Cs[self.s] - Ct[self.r]
        u1 = np.einsum("ij,ij->i", D, tgt.e1[self.r]); u2 = np.einsum("ij,ij->i", D, tgt.e2[self.r])
        h_t, h_s = ht[self.r], hs[self.s]
        cols = [np.ones_like(u1), u1 / h_t, u2 / h_t]                         # row constraint vectors
        rhs = [np.ones(tgt.n), np.zeros(tgt.n), np.zeros(tgt.n)]
        if order >= 3:   # also reproduce tangent quadratics about the target centroid exactly
            if not hasattr(src, "Sig"): src.Sig = second_moments(src)
            if not hasattr(tgt, "Sig"): tgt.Sig = second_moments(tgt)
            E1, E2 = tgt.e1[self.r], tgt.e2[self.r]
            Ss = src.Sig[self.s]
            q = lambda A, B, S: np.einsum("ij,ijk,ik->i", A, S, B)
            cols += [(u1 * u1 + q(E1, E1, Ss)) / h_t**2, (u1 * u2 + q(E1, E2, Ss)) / h_t**2,
                     (u2 * u2 + q(E2, E2, Ss)) / h_t**2]
            St = tgt.Sig; e1, e2 = tgt.e1, tgt.e2
            rhs += [q(e1, e1, St) / tgt.area, q(e1, e2, St) / tgt.area, q(e2, e2, St) / tgt.area]
        self.v = np.stack(cols, 1); self.b = np.stack(rhs, 1); self.k = self.v.shape[1]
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
            self.T = dict(F=t(self.F), U=t(self.U), v=t(self.v), b=t(self.b), r=t(self.r), s=t(self.s),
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
        """Global minimum norm projection: rows reproduce the row constraints (constants, tangent
        linears, and tangent quadratics for order 3), and a_t^T R = a_s^T (columns scaled by 1/a_s).
        Minimum norm solution of [V; C] dw = [r1; r2] by eliminating the block diagonal row
        constraints V: dw = V+ r1 + Pv C^T S^-1 (r2 - C V+ r1), S = C Pv C^T (sparse, n_s x n_s,
        singular by one because of the global area identity, hence a tiny ridge), with iterative
        refinement on the full residual."""
        from scipy.sparse.linalg import splu
        E = len(w); idx = np.arange(E); k = self.k
        V = sp.csr_matrix((self.v.ravel(), ((self.r[:, None] * k + np.arange(k)).ravel(), np.repeat(idx, k))),
                          shape=(self.nt * k, E))                                 # rows ordered (target, q)
        C = sp.csr_matrix((self.at[self.r] / self.as_[self.s], (self.s, idx)), shape=(self.ns, E))
        Mb = np.zeros((self.nt, k, k))
        np.add.at(Mb, self.r, self.v[:, :, None] * self.v[:, None, :])
        Minv = np.linalg.pinv(Mb, rcond=1e-13, hermitian=True)
        Binv = sp.block_diag(list(Minv), format="csr")
        VCt = (V @ C.T).tocsr()
        S = (C @ C.T - VCt.T @ Binv @ VCt).tocsc()
        lu = splu((S + 1e-13 * S.diagonal().mean() * sp.identity(self.ns)).tocsc())
        b1 = self.b.ravel(); b2 = np.ones(self.ns)
        Vp = lambda r1: V.T @ (Binv @ r1)
        w2 = w.copy()
        for _ in range(8):
            r1 = b1 - V @ w2; r2 = b2 - C @ w2
            if max(np.abs(r1).max(), np.abs(r2).max()) < 1e-14: break
            d1 = Vp(r1)
            lam = lu.solve(r2 - C @ d1)
            ct = C.T @ lam
            w2 = w2 + d1 + ct - Vp(V @ ct)
        r1 = V @ w2 - b1; r2 = C @ w2 - b2
        r1 = r1.reshape(self.nt, k)
        return w2, dict(row_const=float(np.abs(r1[:, 0]).max()),
                        row_moments=float(np.abs(r1[:, 1:]).max()),
                        cons=float(np.abs(r2).max()))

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
    k = v.shape[1]
    M = torch.zeros(nt, k, k).index_add(0, r, v[:, :, None] * v[:, None, :])
    res = T["b"] - torch.zeros(nt, k).index_add(0, r, p[:, None] * v)
    lam = torch.linalg.solve(M + 1e-12 * torch.eye(k), res[:, :, None])[:, :, 0]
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
    order = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    lam_neg = 0.0
    tag = f"o{order}_s{seed}"
    torch.manual_seed(seed); torch.set_num_threads(2)
    t0 = time.time()
    quad = Quadrature(2 ** 22)
    M, _, _ = build_meshes(quad)
    tr = field_set(quad, 24, 7)
    graphs, data = [], []
    for a, b in TRAIN_PAIRS:
        g = Graph(M[a], M[b], order=order); T = g.torch()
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
    eval_only = len(sys.argv) > 4 and sys.argv[4] == "eval"   # reuse a saved network, skip training
    if eval_only:
        net.load_state_dict(torch.load(os.path.join(OUT, f"net_{tag}.pt")))
        print(f"[{tag}] eval only: loaded net_{tag}.pt", flush=True)
    for ep in range(0 if eval_only else epochs):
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
    if not eval_only:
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
        key = f"{a}->{b}"; P = Pair(M[a], M[b]); g = Graph(M[a], M[b], order=order)
        res["test"][key], res["diag"][key] = evaluate(P, g, test_fields)
        print(f"[{tag}] {key} {res['diag'][key]}", flush=True)
    del M, quad
    quad = Quadrature(2 ** 23)
    cf = {k: TEST_FIELDS[k](quad.p) for k in ("Y2_2", "Y16_32", "bell")}
    for ne, nj in ((12, 1300), (24, 5200), (48, 20800)):
        s, t = Mesh(cubed(ne), quad), Mesh(jittered(nj, 11 + ne), quad)
        P = Pair(s, t); g = Graph(s, t, order=order); key = f"cs{6*ne*ne}->jit{nj}"
        res["conv"][key], res["conv_diag"][key] = evaluate(P, g, cf)
        res["conv"][key]["h_s"] = float(np.sqrt(4 * np.pi / s.n))
        print(f"[{tag}] conv {key} {res['conv_diag'][key]}", flush=True)
    json.dump(res, open(os.path.join(OUT, f"results_{tag}.json"), "w"), default=float)
    print(f"[{tag}] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
