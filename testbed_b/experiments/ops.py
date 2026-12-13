"""Cell grids, exact overlaps, and transfer operators on the sphere (unit radius).

All grids are latitude-longitude cell grids. Cell areas and overlaps are exact:
area = dlambda * d(sin lat), so the supermesh overlap matrix is a Kronecker
product O = O_mu (x) O_lam and every linear operator below is separable.
Arrays are stored [lat, lon] with latitude ordered north to south.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

TWO_PI = 2.0 * np.pi


class CellGrid:
    def __init__(self, mu_bounds, nlon, lon_offset=0.0, mu_centers=None, name=""):
        mb = np.asarray(mu_bounds, dtype=float)              # descending, length nlat+1
        assert np.all(np.diff(mb) < 0)
        self.name = name
        self.mu_hi, self.mu_lo = mb[:-1], mb[1:]
        self.dmu = self.mu_hi - self.mu_lo
        self.nlat, self.nlon = len(self.dmu), nlon
        self.dlam = TWO_PI / nlon
        self.lam_c = (np.arange(nlon) * self.dlam + lon_offset) % TWO_PI
        self.mu_mid = 0.5 * (self.mu_hi + self.mu_lo)        # centroid in (lam, mu) space
        self.mu_c = self.mu_mid if mu_centers is None else np.asarray(mu_centers, float)
        self.lat_c = np.arcsin(np.clip(self.mu_c, -1, 1))
        self.area = np.outer(self.dmu, np.full(nlon, self.dlam))

    @property
    def shape(self):
        return (self.nlat, self.nlon)


def equiangular_grid(nlat, nlon, name="equiangular"):
    """Cells around torch-harmonics equiangular nodes (poles included as nodes)."""
    theta = np.linspace(0, np.pi, nlat)
    mu_c = np.cos(theta)
    mb = np.concatenate([[1.0], 0.5 * (mu_c[:-1] + mu_c[1:]), [-1.0]])
    return CellGrid(mb, nlon, 0.0, mu_c, name)


def gauss_grid(nlat, nlon, lon_offset=0.0, name="gauss"):
    """Cells whose sin(lat) widths equal the Gauss Legendre weights (nodes north to south)."""
    x, w = np.polynomial.legendre.leggauss(nlat)
    x, w = x[::-1], w[::-1]
    mb = np.concatenate([[1.0], 1.0 - np.cumsum(w)])
    mb[-1] = -1.0
    return CellGrid(mb, nlon, lon_offset, x, name)


# ------------------------------------------------------------------ overlaps
def overlap_mu(s, t):
    hi = np.minimum(s.mu_hi[:, None], t.mu_hi[None, :])
    lo = np.maximum(s.mu_lo[:, None], t.mu_lo[None, :])
    return np.clip(hi - lo, 0.0, None)


def _arc_overlap(c1, d1, c2, d2):
    """Overlap lengths and overlap centers of periodic arcs [c-d/2, c+d/2]."""
    L = np.zeros((len(c1), len(c2)))
    C = np.zeros((len(c1), len(c2)))
    for shift in (-TWO_PI, 0.0, TWO_PI):
        lo = np.maximum((c1 - d1 / 2)[:, None], (c2 - d2 / 2 + shift)[None, :])
        hi = np.minimum((c1 + d1 / 2)[:, None], (c2 + d2 / 2 + shift)[None, :])
        ov = np.clip(hi - lo, 0.0, None)
        C += ov * (0.5 * (lo + hi) - c1[:, None])           # center relative to source center
        L += ov
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.where(L > 0, C / np.where(L > 0, L, 1), 0.0)
    return L, C


def overlap_lam(s, t):
    return _arc_overlap(s.lam_c, s.dlam, t.lam_c, t.dlam)


def overlap_mu_centers(s, t):
    hi = np.minimum(s.mu_hi[:, None], t.mu_hi[None, :])
    lo = np.maximum(s.mu_lo[:, None], t.mu_lo[None, :])
    return 0.5 * (hi + lo) - s.mu_mid[:, None]


# ------------------------------------------------------------- operators
class Transfer:
    """Separable conservative operators between a source and a target cell grid."""

    def __init__(self, src, tgt):
        self.src, self.tgt = src, tgt
        Omu = overlap_mu(src, tgt)
        Olam, Clam = overlap_lam(src, tgt)
        self.Omu, self.Olam = Omu, Olam
        # first order conservative map W = D_T^-1 O^T  (separable)
        self.Wmu = Omu.T / tgt.dmu[:, None]
        self.Wlam = Olam.T / tgt.dlam
        # aggregation A = D_S^-1 O
        self.Amu = Omu / src.dmu[:, None]
        self.Alam = Olam / src.dlam
        # G = A D_T^-1 A^T, pseudo inverse factors B = D_T^-1 A^T G^-1
        Gmu = self.Amu @ (self.Amu.T / tgt.dmu[:, None])
        Glam = self.Alam @ (self.Alam.T / tgt.dlam)
        self.rank_ok = (np.linalg.matrix_rank(self.Amu) == src.nlat and
                        np.linalg.matrix_rank(self.Alam) == src.nlon)
        if self.rank_ok:      # projection only defined when A has full row rank
            self.Bmu = (self.Amu.T / tgt.dmu[:, None]) @ np.linalg.inv(Gmu)
            self.Blam = (self.Alam.T / tgt.dlam) @ np.linalg.inv(Glam)
        # second order offsets (overlap centroid minus source centroid)
        self.Mmu = overlap_mu_centers(src, tgt).T            # [t, s]
        self.Mlam = Clam.T

    # -- linear maps -------------------------------------------------------
    def W(self, X):
        return self.Wmu @ X @ self.Wlam.T

    def A(self, Y):
        return self.Amu @ Y @ self.Alam.T

    def project(self, Z, X):
        """Closest source consistent field to Z (Proposition 3.3)."""
        return Z + self.Bmu @ (X - self.A(Z)) @ self.Blam.T

    # -- second order, limited, conservative --------------------------------
    def fv2(self, X, limit=True):
        s = self.src
        # slopes in lam (periodic) and mu (one sided at poles)
        Xe, Xw = np.roll(X, -1, 1), np.roll(X, 1, 1)
        dl = s.dlam
        sl_c = (Xe - Xw) / (2 * dl)
        sl_f, sl_b = (Xe - X) / dl, (X - Xw) / dl
        m = s.mu_mid
        Xn = np.vstack([X[:1], X[:-1]]); Xs = np.vstack([X[1:], X[-1:]])
        mn = np.concatenate([[m[0]], m[:-1]]); ms = np.concatenate([m[1:], [m[-1]]])
        with np.errstate(invalid="ignore", divide="ignore"):
            sm_f = np.where((mn - m)[:, None] != 0, (Xn - X) / (mn - m)[:, None], 0.0)
            sm_b = np.where((m - ms)[:, None] != 0, (X - Xs) / (m - ms)[:, None], 0.0)
        sm_c = 0.5 * (sm_f + sm_b)
        sm_c[0], sm_c[-1] = sm_b[0], sm_f[-1]                 # one sided at the polar rows
        if limit:
            def mc(c, f, b):
                return np.where(f * b > 0, np.sign(c) * np.minimum(np.abs(c), 2 * np.minimum(np.abs(f), np.abs(b))), 0.0)
            sl, sm = mc(sl_c, sl_f, sl_b), mc(sm_c, sm_f, sm_b)
            # Barth Jespersen style scaling so corner values stay within neighbor bounds
            nb = [X, Xe, Xw, Xn, Xs, np.roll(Xn, -1, 1), np.roll(Xn, 1, 1), np.roll(Xs, -1, 1), np.roll(Xs, 1, 1)]
            mx, mnv = np.max(nb, axis=0), np.min(nb, axis=0)
            hm = 0.5 * s.dmu[:, None]
            dev = np.abs(sl) * dl / 2 + np.abs(sm) * hm
            room = np.minimum(mx - X, X - mnv)
            with np.errstate(invalid="ignore", divide="ignore"):
                phi = np.where(dev > 0, np.clip(room / dev, 0, 1), 1.0)
            sl, sm = sl * phi, sm * phi
        else:
            sl, sm = sl_c, sm_c
        return (self.W(X)
                + (self.Wmu * self.Mmu) @ sm @ self.Wlam.T
                + self.Wmu @ sl @ (self.Wlam * self.Mlam).T)

    # -- sparse general form (for timing a non separable mesh pair) --------
    def sparse_operators(self):
        O = sp.kron(sp.csr_matrix(self.Omu), sp.csr_matrix(self.Olam)).tocsr()
        dS = np.kron(self.src.dmu, np.full(self.src.nlon, self.src.dlam))
        dT = np.kron(self.tgt.dmu, np.full(self.tgt.nlon, self.tgt.dlam))
        W = (sp.diags(1 / dT) @ O.T).tocsr()
        A = (sp.diags(1 / dS) @ O).tocsr()
        G = (A @ sp.diags(1 / dT) @ A.T).tocsc()
        lu = spla.splu(G)
        At_DT = (sp.diags(1 / dT) @ A.T).tocsr()
        return W, A, At_DT, lu


def bilinear_matrices(src, tgt):
    """Separable bilinear interpolation of source centre values to target centres."""
    ls, lt = src.lat_c, tgt.lat_c                        # descending
    Lphi = np.zeros((tgt.nlat, src.nlat))
    for j, phi in enumerate(lt):
        if phi >= ls[0]:
            Lphi[j, 0] = 1.0
        elif phi <= ls[-1]:
            Lphi[j, -1] = 1.0
        else:
            i = np.searchsorted(-ls, -phi) - 1
            w = (ls[i] - phi) / (ls[i] - ls[i + 1])
            Lphi[j, i], Lphi[j, i + 1] = 1 - w, w
    Llam = np.zeros((tgt.nlon, src.nlon))
    for j, lam in enumerate(tgt.lam_c):
        x = (lam - src.lam_c[0]) / src.dlam
        i = int(np.floor(x)) % src.nlon
        w = x - np.floor(x)
        Llam[j, i] += 1 - w
        Llam[j, (i + 1) % src.nlon] += w
    return Lphi, Llam


# ---------------------------------------------------------------- physics
GAMMA = 0.05          # K per m of height anomaly (air temperature proxy)
RHO_CP_CH = 1.45      # W m-2 per (m s-1 K)
RHO_CD = 1.44e-3      # kg m-3 (stress = rho C_D |U|^2)


def sst(mu):
    return 300.0 - 30.0 * mu ** 2


def fluxes(h, u, v, mu):
    """Bulk sensible heat flux and stress magnitude; nonlinear in the states."""
    speed = np.sqrt(u ** 2 + v ** 2 + 1.0)
    ta = 288.0 + GAMMA * (h - 1.0e4)
    shf = RHO_CP_CH * speed * (ta - sst(mu)[:, None])
    tau = RHO_CD * speed ** 2
    return shf, tau


def wl2(Y, Ytrue, area):
    """Area weighted relative L2 error."""
    return float(np.sqrt(np.sum(area * (Y - Ytrue) ** 2) / np.sum(area * Ytrue ** 2)))


def wl2_anom(Y, Ytrue, area):
    """Relative L2 error of the anomaly about the true area weighted mean."""
    m = np.sum(area * Ytrue) / np.sum(area)
    return float(np.sqrt(np.sum(area * (Y - Ytrue) ** 2) / np.sum(area * (Ytrue - m) ** 2)))
