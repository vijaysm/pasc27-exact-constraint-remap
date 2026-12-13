"""Second order consistent projection.

The projection of Proposition 3.4 uses the piecewise constant aggregation A. On non nested meshes the true target
averages violate Ay = x by O(h) in straddling cells, which limits the projected map to first order. Here A is
replaced by A2: aggregate an unlimited linear reconstruction of the target field over the overlaps. A2 preserves the
global integral exactly (the reconstruction keeps each target cell mean), and its defect on smooth fields is O(h^2).
y = z + D_T^-1 A2^T G2^-1 (x - A2 z), G2 = A2 D_T^-1 A2^T, solved by conjugate gradients.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import ops
from umesh import UTransfer, build_fv2_fast


class HOStructured:
    """A2 = P1 Y Q1^T + P2 Y Q2^T for latitude longitude cell grids (target -> source)."""

    def __init__(self, src, tgt):
        R = ops.Transfer(tgt, src)                     # reversed roles: target cells are the 'source' of A2
        t = tgt
        # unlimited slopes on the target grid as linear difference operators
        nl, no = t.nlat, t.nlon
        m = t.mu_mid
        Dmu = np.zeros((nl, nl))
        for i in range(nl):
            if i == 0:
                Dmu[i, i], Dmu[i, i + 1] = 1 / (m[0] - m[1]), -1 / (m[0] - m[1])
            elif i == nl - 1:
                Dmu[i, i - 1], Dmu[i, i] = 1 / (m[i - 1] - m[i]), -1 / (m[i - 1] - m[i])
            else:
                Dmu[i, i - 1] += 0.5 / (m[i - 1] - m[i]); Dmu[i, i] -= 0.5 / (m[i - 1] - m[i])
                Dmu[i, i] += 0.5 / (m[i] - m[i + 1]); Dmu[i, i + 1] -= 0.5 / (m[i] - m[i + 1])
        Dlam = np.zeros((no, no)); dl = t.dlam
        for j in range(no):
            Dlam[j, (j + 1) % no] += 1 / (2 * dl); Dlam[j, (j - 1) % no] -= 1 / (2 * dl)
        # A2 y = Wmu Y Wlam^T + (Wmu*Mmu) (Dmu Y) Wlam^T + Wmu (Y Dlam^T) (Wlam*Mlam)^T
        self.P1 = R.Wmu + (R.Wmu * R.Mmu) @ Dmu; self.Q1 = R.Wlam
        self.P2 = R.Wmu; self.Q2 = (R.Wlam * R.Mlam) @ Dlam
        self.dT = t.area; self.shape_s = (src.nlat, src.nlon); self.shape_t = (nl, no)

    def A2(self, Y):
        return self.P1 @ Y @ self.Q1.T + self.P2 @ Y @ self.Q2.T

    def A2T(self, X):
        return self.P1.T @ X @ self.Q1 + self.P2.T @ X @ self.Q2

    def project(self, Z, X, tol=1e-13):
        r = X - self.A2(Z)
        G = lambda v: self.A2(self.A2T(v.reshape(self.shape_s)) / self.dT).ravel()
        op = spla.LinearOperator((r.size, r.size), matvec=G, dtype=float)
        lam, info = spla.cg(op, r.ravel(), rtol=tol, maxiter=2000)
        assert info == 0, info
        return Z + self.A2T(lam.reshape(self.shape_s)) / self.dT


class HOUnstructured:
    """Explicit sparse A2 from least squares gradients on the target mesh and exact overlap centroids."""

    def __init__(self, S, T, O, moms, factor=True):
        rows, cols, mom = moms
        R = UTransfer(T, S, O.T.tocsr(), (np.array(cols), np.array(rows), np.array(mom)), factor=False)
        build_fv2_fast(R)
        n_t = T.n
        # value at overlap p = y[r_p] + g[r_p] . off_p, with g = Gop y (3 sparse operators)
        P = len(R.rows)
        sel = sp.csr_matrix((np.ones(P), (np.arange(P), R.rows)), shape=(P, n_t))
        V = sel.copy()
        for d in range(3):
            V = V + sp.diags(R.ov_off[:, d]) @ sel @ R.Gop[d]
        agg = sp.csr_matrix((R.ovarea / S.area[R.cols], (R.cols, np.arange(P))), shape=(S.n, P))
        self.A2m = (agg @ V).tocsr()
        G = (self.A2m @ sp.diags(1 / T.area) @ self.A2m.T).tocsc()
        self.lu = spla.splu(G) if factor else None          # factor=False: only A2m is needed (tproj)
        self.AtD = (sp.diags(1 / T.area) @ self.A2m.T).tocsr()

    def project(self, z, x):
        return z + self.AtD @ self.lu.solve(x - self.A2m @ z)


class HOStructuredLU(HOStructured):
    """Same operator as HOStructured, assembled as a sparse matrix (row major ravel: P Y Q^T -> kron(P, Q) y)
    and solved with a sparse LU factorization computed once, as on unstructured meshes."""

    def __init__(self, src, tgt, factor=True):
        super().__init__(src, tgt)
        S = lambda M: sp.csr_matrix(np.where(np.abs(M) > 1e-300, M, 0.0))
        self.A2m = (sp.kron(S(self.P1), S(self.Q1)) + sp.kron(S(self.P2), S(self.Q2))).tocsr()
        self.A2m.eliminate_zeros()
        dTi = sp.diags(1 / self.dT.ravel())
        self.lu = spla.splu((self.A2m @ dTi @ self.A2m.T).tocsc()) if factor else None
        self.AtD = (dTi @ self.A2m.T).tocsr()

    def project(self, Z, X):
        z = Z.ravel()
        return (z + self.AtD @ self.lu.solve(X.ravel() - self.A2m @ z)).reshape(self.shape_t)
