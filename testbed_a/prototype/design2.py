"""Design 2: a learned linear map, made exact by projection, limited by CAAS.

No mesh intersection is computed at application time. For each target cell the
candidate sources are those within a radius h_t + h_s (h = sqrt(cell area)), plus,
for coverage, every source cell paired with its nearest target cell.
A small network scores each (target, source) pair from rotation invariant,
scale free features.

  A  softmax weights trained to imitate first order overlap weights, then Sinkhorn
     scaling, so the map is nonnegative, consistent (rows sum to 1) and conservative.
  B  A, fine tuned on a field loss (cell average error on random training fields),
     then Sinkhorn. Still monotone, consistent, conservative.
  C  signed weights (A plus a learned correction) trained on the field loss, then the
     minimum norm exact affine projection onto consistency and conservation, then
     CAAS with bounds from the sources that A considers overlapping.
"""
import sys, time, json
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree
from remap_core import *
from common import *
from mlp import MLP


class Cand:
    def __init__(self, src, tgt, c=1.0):
        cs, ct = normalize(src.centroid), normalize(tgt.centroid)
        hs, ht = np.sqrt(src.area), np.sqrt(tgt.area)
        ts = cKDTree(cs)
        hs_near = hs[ts.query(ct)[1]]
        lists = ts.query_ball_point(ct, c * (ht + hs_near))
        r = np.concatenate([np.full(len(l), i) for i, l in enumerate(lists)])
        s = np.concatenate([np.asarray(l, int) for l in lists])
        nt_of_s = cKDTree(ct).query(cs)[1]                       # coverage edges
        r = np.concatenate([r, nt_of_s]); s = np.concatenate([s, np.arange(src.n)])
        key = np.unique(r.astype(np.int64) * src.n + s)
        self.r, self.s = (key // src.n).astype(int), (key % src.n).astype(int)
        self.nt, self.ns = tgt.n, src.n
        self.indptr = np.searchsorted(self.r, np.arange(tgt.n + 1))
        d = np.linalg.norm(ct[self.r] - cs[self.s], axis=1)
        dmin_t = np.minimum.reduceat(d, self.indptr[:-1])
        d_s_nearest_t = np.linalg.norm(cs - ct[nt_of_s], axis=1)
        ncand = np.diff(self.indptr)
        h_t, h_s = ht[self.r], hs[self.s]
        F = np.stack([d / h_t, d / h_s, np.log(src.area[self.s] / tgt.area[self.r]),
                      d / (dmin_t[self.r] + 1e-3 * h_t), d / (d_s_nearest_t[self.s] + 1e-3 * h_s),
                      d / (h_t + h_s), np.log(ncand[self.r])], 1)
        self.F = F
        self.at, self.as_ = tgt.area, src.area

    def seg_softmax(self, z):
        zmax = np.maximum.reduceat(z, self.indptr[:-1])
        e = np.exp(z - zmax[self.r])
        return e / np.add.reduceat(e, self.indptr[:-1])[self.r]

    def seg_sum(self, v):
        return np.add.reduceat(v, self.indptr[:-1], axis=0)

    def matrix(self, w):
        return sp.csr_matrix((w, (self.r, self.s)), shape=(self.nt, self.ns))

    def r1_targets(self, P):
        """First order overlap weights restricted to the candidate pattern (renormalized),
        and the fraction of overlap mass the pattern captures."""
        R1 = P.R1.tocsr()
        q = np.asarray(R1[self.r, self.s]).ravel()
        recall = self.seg_sum(q)
        return q / recall[self.r], np.sum(self.at * recall) / self.at.sum()

    def sinkhorn(self, w, iters=3000, tol=1e-14):
        K = self.at[self.r] * w
        u, v = np.ones(self.nt), np.ones(self.ns)
        for it in range(iters):
            v = self.as_ / np.bincount(self.s, K * u[self.r], minlength=self.ns)
            u = self.at / self.seg_sum(K * v[self.s])
            col = np.bincount(self.s, K * u[self.r] * v[self.s], minlength=self.ns)
            err = np.max(np.abs(col - self.as_) / self.as_)
            if err < tol:
                break
        return u[self.r] * K * v[self.s] / self.at[self.r], err, it + 1

    def project(self, w):
        """Minimum Frobenius norm change on the pattern so that rows sum to 1 and
        a_t^T R = a_s^T exactly (to solver tolerance)."""
        nnz = len(w)
        C = sp.vstack([sp.csr_matrix((np.ones(nnz), (self.r, np.arange(nnz))), shape=(self.nt, nnz)),
                       sp.csr_matrix((self.at[self.r], (self.s, np.arange(nnz))), shape=(self.ns, nnz))]).tocsr()
        res = np.concatenate([np.ones(self.nt), self.as_]) - C @ w
        dw = lsqr(C, res, atol=1e-15, btol=1e-15, iter_lim=20000)[0]
        return w + dw


def field_data(P, src, tgt, fields):
    X = np.stack([src.averages(f) for f in fields], 1)
    REF = np.stack([tgt.averages(f) for f in fields], 1)
    return X, REF


def train(cands, nets, mode, epochs, lr, data=None, base=None):
    """mode 'ce': cross entropy to first order weights.  mode 'field': cell average error.
    For 'signed', weights = softmax(base) + linear correction from nets."""
    net = nets
    rng = np.random.default_rng(1)
    for ep in range(epochs):
        tot = 0
        for i in rng.permutation(len(cands)):
            c = cands[i]
            z = net.forward(c.F)[:, 0]
            if mode == "ce":
                p = c.seg_softmax(z)
                g = c.at[c.r] * (p - c.q) / c.at.sum()
                tot += -np.sum(c.at[c.r] * c.q * np.log(p + 1e-30)) / c.at.sum()
            else:
                X, REF = data[i]
                if mode == "field":
                    p = c.seg_softmax(z)
                else:
                    p = c.pA + 0.1 * z
                Y = c.seg_sum(p[:, None] * X[c.s])
                E = Y - REF
                nrm = np.sum(c.at[:, None] * REF ** 2)
                tot += np.sum(c.at[:, None] * E ** 2) / nrm
                ge = 2 * np.sum(c.at[c.r, None] * E[c.r] * X[c.s], 1) / nrm
                rowsum = c.seg_sum(p) - 1.0                      # soft consistency penalty
                ge = ge + 2.0 * rowsum[c.r] * c.at[c.r] / c.at.sum()
                if mode == "field":
                    g = p * (ge - c.seg_sum(p * ge)[c.r])
                else:
                    g = 0.1 * ge
            net.backward(g[:, None], lr=lr, wd=1e-5)
        if ep % max(1, epochs // 5) == 0 or ep == epochs - 1:
            print(f"  {mode} epoch {ep} loss {tot/len(cands):.3e}", flush=True)


def main():
    t0 = time.time()
    quad = Quadrature(2 ** 22)
    M, _, _ = build_meshes(quad)
    tr_fields = field_set(quad, 24, 7)
    cands, data = [], []
    for a, b in TRAIN_PAIRS:
        P = Pair(M[a], M[b]); c = Cand(M[a], M[b])
        c.q, rec = c.r1_targets(P)
        cands.append(c); data.append(field_data(P, M[a], M[b], tr_fields))
    print(f"train pairs ready {time.time()-t0:.0f}s, edges per target cell ~{np.mean([len(c.r)/c.nt for c in cands]):.1f}", flush=True)
    allF = np.concatenate([c.F for c in cands])

    netA = MLP([7, 64, 64, 1], seed=0); netA.set_scaling(allF)
    train(cands, netA, "ce", 150, 2e-3)
    import copy
    netB = copy.deepcopy(netA)
    train(cands, netB, "field", 150, 5e-4, data)
    for c in cands:
        c.pA = c.seg_softmax(netA.forward(c.F)[:, 0])
    netC = MLP([7, 64, 64, 1], seed=3); netC.set_scaling(allF)
    for W in netC.W[-1:]:
        W *= 0.01
    train(cands, netC, "signed", 150, 5e-4, data)

    test_fields = {k: f(quad.p) for k, f in TEST_FIELDS.items()}
    rand = field_set(quad, 20, 99)
    allf = list(test_fields.items()) + [(f"rand{i}", r) for i, r in enumerate(rand)]
    results, diag, maps = {}, {}, {}
    for a, b in TEST_PAIRS:
        key = f"{a}->{b}"
        P = Pair(M[a], M[b]); c = Cand(M[a], M[b])
        c.q, recall = c.r1_targets(P)
        tb = time.time()
        pA = c.seg_softmax(netA.forward(c.F)[:, 0])
        wA, errA, itA = c.sinkhorn(pA)
        wB, errB, itB = c.sinkhorn(c.seg_softmax(netB.forward(c.F)[:, 0]))
        # Sinkhorn converges slowly on these sparse patterns; finish with the exact projection
        wA, wB = c.project(wA), c.project(wB)
        minA, minB = wA.min(), wB.min()
        wC = c.project(pA + 0.1 * netC.forward(c.F)[:, 0])
        RA, RB, RC = c.matrix(wA), c.matrix(wB), c.matrix(wC)
        build = time.time() - tb
        # CAAS bounds for C: sources that A gives at least 1 percent weight
        keep = pA > 0.01
        def bnd(x, keep=keep, c=c):
            lo = np.minimum.reduceat(np.where(keep, x[c.s], np.inf), c.indptr[:-1])
            hi = np.maximum.reduceat(np.where(keep, x[c.s], -np.inf), c.indptr[:-1])
            return lo, hi
        diag[key] = dict(candidate_recall=recall, edges_per_cell=len(c.r) / c.nt,
                         sinkhorn_A=(errA, itA), sinkhorn_B=(errB, itB), min_weight_A_after_proj=minA, min_weight_B_after_proj=minB,
                         weight_L1_err_A=float(np.sum(P.at * np.asarray(abs(RA - P.R1).sum(1)).ravel()) / P.at.sum()),
                         C_neg_weight_frac=float(np.mean(wC < 0)),
                         C_rowsum_err=float(np.max(np.abs(np.asarray(RC.sum(1)).ravel() - 1))),
                         C_cons_err=float(np.max(np.abs(RC.T @ P.at - P.as_) / P.as_)),
                         build_seconds=build)
        maps[key] = (P, RA, RB, RC, bnd)
        results[key] = {}
        caas_change = []
        for fname, f in allf:
            x, ref = M[a].averages(f), M[b].averages(f)
            lo, hi = bnd(x)
            yC = RC @ x
            yCc = caas(yC, lo, hi, P.at, np.dot(P.as_, x))
            caas_change.append(np.sqrt(np.sum(P.at * (yCc - yC) ** 2) / np.sum(P.at * yC ** 2)))
            lo2, hi2 = P.bounds(x)
            out = {"R1 (exact overlaps)": P.R1 @ x, "R2+CAAS strict": caas(P.R2 @ x, lo2, hi2, P.at, np.dot(P.as_, x)),
                   "A learned overlaps": RA @ x, "B learned, field loss": RB @ x,
                   "C signed, projected": yC, "C signed+proj+CAAS": yCc}
            results[key][fname] = {m: metrics(y, ref, P.at, x, P.as_) for m, y in out.items()}
        diag[key]["C_CAAS_relative_change_mean"] = float(np.mean(caas_change))
        print(key, {k: (np.round(v, 4) if isinstance(v, float) else v) for k, v in diag[key].items()}, flush=True)

    mnames = ["R1 (exact overlaps)", "R2+CAAS strict", "A learned overlaps", "B learned, field loss",
              "C signed, projected", "C signed+proj+CAAS"]
    print("\nmean over the 4 unseen test pairs (L1 / L2 / Linf normalized; max extrema violation; max conservation error)")
    groups = {k: [k] for k in TEST_FIELDS} | {"random(20)": [f"rand{i}" for i in range(20)]}
    for g, fl in groups.items():
        print(f"\n[{g}]")
        for m in mnames:
            vals = np.array([[results[p][f][m][k] for k in ("L1", "L2", "Linf")] for p in results for f in fl])
            ex = max(results[p][f][m]["overshoot"] + results[p][f][m]["undershoot"] for p in results for f in fl)
            cons = max(results[p][f][m]["cons"] for p in results for f in fl)
            print(f"  {m:24s} {vals[:,0].mean():.3e} {vals[:,1].mean():.3e} {vals[:,2].mean():.3e}  extrema {ex:.1e}  cons {cons:.1e}")

    # two way test between jit2500 and vr4000: 100 round trips, Y2_2 and bell
    P12, RA12, RB12, RC12, b12 = maps["jit2500->vr4000"]
    P21, RA21, RB21, RC21, b21 = maps["vr4000->jit2500"]
    tw = {}
    for fname in ("Y2_2", "bell"):
        x0 = M["jit2500"].averages(test_fields[fname])
        for m, step in {
            "R1": lambda x: P21.R1 @ (P12.R1 @ x),
            "R2+CAAS strict": lambda x: (lambda y: caas(P21.R2 @ y, *P21.bounds(y), P21.at, np.dot(P21.as_, y)))(
                caas(P12.R2 @ x, *P12.bounds(x), P12.at, np.dot(P12.as_, x))),
            "A": lambda x: RA21 @ (RA12 @ x), "B": lambda x: RB21 @ (RB12 @ x),
            "C+CAAS": lambda x: (lambda y: caas(RC21 @ y, *b21(y), P21.at, np.dot(P21.as_, y)))(
                caas(RC12 @ x, *b12(x), P12.at, np.dot(P12.as_, x))),
        }.items():
            x = x0.copy()
            for _ in range(100):
                x = step(x)
            tw[(fname, m)] = metrics(x, x0, P12.as_, x0, P12.as_)
            print(f"two way x100 {fname:5s} {m:16s} L2 {tw[(fname,m)]['L2']:.3e} Linf {tw[(fname,m)]['Linf']:.3e} "
                  f"cons {tw[(fname,m)]['cons']:.1e} extrema {tw[(fname,m)]['overshoot']+tw[(fname,m)]['undershoot']:.1e}", flush=True)
    json.dump({"results": results, "diag": diag, "two_way": {f"{k[0]}|{k[1]}": v for k, v in tw.items()}},
              open("results_design2.json", "w"), indent=1, default=float)
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
