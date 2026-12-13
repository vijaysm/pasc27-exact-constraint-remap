"""Shared setup for the v3 experiments: Designs 1 and 2 of the Testbed A prototype, evaluated on the
unstructured mesh pair of Testbed B (cubed sphere ne 16*2^k -> icosahedral Voronoi level 5+k, exact
overlaps), with the test fields, exact cell averages, error metric and classical baselines of Testbed B.

The Testbed B modules (analytic, umesh, hoproj) are imported unmodified from ../testbed_b/experiments.
The Testbed A prototype is imported unmodified from ../testbed_a/prototype.
"""
import os, sys, pickle, numpy as np, scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "testbed_b", "experiments"))
sys.path.insert(0, os.environ.get("PROTO", os.path.join(HERE, "..", "testbed_a", "prototype")))   # path configurable

import analytic as an                                                    # Testbed B code
from umesh import cubed_sphere, voronoi_mesh, overlaps, UTransfer, build_fv2_fast, fv2_fast   # Testbed B code
from hoproj import HOUnstructured                                       # Testbed B code
from remap_core import caas, metrics, normalize                        # Testbed A prototype

CACHE = os.environ.get("V3_CACHE", os.path.join(HERE, "cache"))


def pair_path(k):
    return os.path.join(CACHE, f"upair_L{k}.pkl")


def build_pair(k):
    """Exactly as refine_study.build() in the Testbed B code (without the linear interpolation matrix)."""
    os.makedirs(CACHE, exist_ok=True)
    if os.path.exists(pair_path(k)):
        return pickle.load(open(pair_path(k), "rb"))
    S = cubed_sphere(16 * 2 ** k); T = voronoi_mesh(5 + k)
    O, moms = overlaps(S, T)
    pickle.dump((S, T, O, moms), open(pair_path(k), "wb"))
    return S, T, O, moms


def errs(Y, Yt, w):
    """The Testbed B metric (refine_study.errs): relative to the deviation about the area mean."""
    m = np.sum(w * Yt)
    return {"l2": float(np.sqrt(np.sum(w * (Y - Yt) ** 2) / np.sum(w * (Yt - m) ** 2))),
            "linf": float(np.abs(Y - Yt).max() / np.abs(Yt - m).max())}


class MeshView:
    """What the Design 2 candidate builder needs from a mesh: centroids, areas, size."""
    def __init__(self, M):
        self.centroid = M.center.copy(); self.area = M.area.copy(); self.n = M.n


class MeshPair:
    """Adapter that gives the Design 1 and Design 2 code the attributes of remap_core.Pair,
    built from the exact overlaps and least squares gradients of Testbed B.

    R1 = FV1 of Testbed B (W); R2 = FV2 of Testbed B without the Barth Jespersen limiter, assembled as a matrix;
    strict bounds = min and max over overlapping source cells; extended bounds add the vertex
    sharing neighbours of those source cells (the FV2 stencil of Testbed B)."""

    def __init__(self, S, T, O, moms, proj=True):
        # proj=False for a fine to coarse pair, where the aggregation Gram matrix is singular and the
        # source consistent projections P and P2 are not defined (Design 3 on Testbed B is coarse to fine only)
        U = UTransfer(S, T, O, moms, factor=proj); build_fv2_fast(U)
        self.U, self.S, self.T = U, S, T
        self.H = HOUnstructured(S, T, O, moms) if proj else None
        self.at, self.as_ = T.area.copy(), S.area.copy()
        self.A = O.T.tocsr()                                             # target x source overlap areas
        self.A.sort_indices()
        self.R1 = U.W.tocsr()
        Dt = sp.diags(1.0 / T.area)
        corr = None
        for d in range(3):
            Dd = sp.csr_matrix((U.ovarea * U.ov_off[:, d], (U.cols, U.rows)), shape=(T.n, S.n))
            term = Dd @ U.Gop[d]
            corr = term if corr is None else corr + term
        self.R2 = (self.R1 + Dt @ corr).tocsr()
        self.Gop = U.Gop
        self.src, self.tgt = MeshView(S), MeshView(T)
        self.tgt.n = T.n
        self.nb = U.nb

    def grad_norm(self, x):
        return np.sqrt(sum((G @ x) ** 2 for G in self.Gop))

    def bounds(self, x, extended=False):
        A = self.A
        if extended:
            xl = np.array([min(x[i], x[n].min()) for i, n in enumerate(self.nb)])
            xh = np.array([max(x[i], x[n].max()) for i, n in enumerate(self.nb)])
        else:
            xl = xh = x
        lo = np.minimum.reduceat(xl[A.indices], A.indptr[:-1])
        hi = np.maximum.reduceat(xh[A.indices], A.indptr[:-1])
        return lo, hi

    # classical operators of Testbed B
    def fv1(self, x): return self.U.W @ x
    def fv2(self, x): return fv2_fast(self.U, x)
    def fv2u(self, x): return fv2_fast(self.U, x, limit=False)
    def fv2p(self, x): return self.U.project(fv2_fast(self.U, x), x)
    def fv2p2(self, x): return self.H.project(fv2_fast(self.U, x), x)


def field_funs():
    """The four scalar fields of Testbed B, plus the height fields of TC2 and RH4. The relative error about the mean is
    invariant under an affine change of h with positive slope, and every map here commutes with it,
    so the unscaled analytic heights give the same errors as the rescaled ones of Testbed B."""
    f = {n: (lambda la, lo, n=n: an.scalar(n, la, lo)) for n in an.SCALARS}
    f["TC2_h"] = lambda la, lo: an.state("TC2", la, lo)[0]
    f["RH4_h"] = lambda la, lo: an.state("RH4", la, lo)[0]
    return f


def exact_averages(S, T, k, fun):
    """As refine_study.classical(): refine=1 on the target at levels 0 and 1, 0 beyond; source one more."""
    ref = 1 if k <= 1 else 0
    return an.unstructured_avg(S, fun, refine=ref + 1), an.unstructured_avg(T, fun, refine=ref)
