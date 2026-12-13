"""Projection with agglomerated constraints.

The source consistent projections P and P2 impose one constraint per source cell. Where a source cell (or the
ocean part of a coastal source cell) is much smaller than the target cells it overlaps, the target locally has
fewer degrees of freedom than constraints and the Gram matrix C D^-1 C^T becomes singular or nearly so. Examples:
the polar triangles of a latitude longitude source mapped to a cubed sphere target, and sliver ocean parts of
coastal source cells next to a land mask.

Rule: a source cell j is small when its effective area e_j (its area, or the area of its ocean part) is below
tau times the area of its dominant target cell t(j) (the target cell it overlaps most). Small cells are merged
into one constraint per dominant target cell (their effective area weighted integral); other cells keep their
own constraint. Local conservation is then imposed at the scale of the target cell wherever the source is
locally finer than the target, which is the finest scale the target can resolve, and at the source cell scale
elsewhere. The global integral is preserved exactly because every source cell belongs to exactly one group.
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla


def groups(O, e, t_area, tau):
    """O: overlap areas, n_src x n_tgt (restricted to active target cells). e: effective source areas.
    Returns (gid per source cell, -1 for cells with e == 0, number of groups, number of small cells)."""
    O = O.tocsr()
    n_s = O.shape[0]
    dom = np.asarray(O.argmax(axis=1)).ravel()
    small = (e > 0) & (e < tau * t_area[dom])
    gid = -np.ones(n_s, int)
    big = np.flatnonzero((e > 0) & ~small)
    gid[big] = np.arange(big.size)
    u, inv = np.unique(dom[small], return_inverse=True)
    gid[np.flatnonzero(small)] = big.size + inv
    return gid, big.size + u.size, int(small.sum())


class AggProj:
    """Projection of z onto {G C y = G r}, G the effective area weighted group sum. C rows are source means
    (C y = r means mean over source cell j equals r_j). Returns None if the Gram matrix cannot be factored."""
    def __init__(self, C, e, gid, ng, t_area):
        act = gid >= 0
        G = sp.csr_matrix((e[act], (gid[act], np.flatnonzero(act))), shape=(ng, C.shape[0]))
        self.G = G
        self.C = (G @ C).tocsr()
        Dti = sp.diags(1 / t_area)
        self.CtD = (Dti @ self.C.T).tocsr()
        try:
            self.lu = spla.splu((self.C @ Dti @ self.C.T).tocsc())
        except RuntimeError:
            self.lu = None
        self.n = ng

    def __call__(self, z, r):
        if self.lu is None:
            return None
        return z + self.CtD @ self.lu.solve(self.G @ r - self.C @ z)


def gram_cond_estimate(C, t_area, k=1):
    """Smallest and largest eigenvalue of C D^-1 C^T (symmetric positive semidefinite), by ARPACK."""
    M = (C @ sp.diags(1 / t_area) @ C.T).tocsc()
    lmax = spla.eigsh(M, k=1, which="LA", return_eigenvectors=False)[0]
    try:
        lmin = spla.eigsh(M, k=1, sigma=0, which="LM", return_eigenvectors=False)[0]
    except Exception:
        lmin = np.nan
    return float(lmin), float(lmax)
