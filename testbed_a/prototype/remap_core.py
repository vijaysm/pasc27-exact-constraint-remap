"""Core tools for the neural remap prototype on the unit sphere.

Everything here is classical and deterministic:
  * mesh generators (cells are spherical Voronoi regions of generator points)
  * a shared quasi uniform quadrature (Fibonacci points) used for overlap areas
    and for "exact" cell averages, so map error is measured against the same
    integration rule the maps use
  * first order (R1) and second order (R2, linear reconstruction) conservative maps
  * CAAS style clip and assured sum limiter
  * analytic test fields and metrics

Limitation (stated in the doc): overlap areas come from quadrature point counts,
not from exact polygon intersection. Within this setting the maps are exactly
conservative and consistent with respect to the discrete areas.
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

FOUR_PI = 4.0 * np.pi


# ----------------------------------------------------------------- geometry
def normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def fibonacci(n, offset=0.5):
    i = np.arange(n) + offset
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = np.pi * (3.0 - np.sqrt(5.0)) * i
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def cubed(ne):
    """Centers of an equiangular cubed sphere with ne x ne cells per face."""
    a = (np.arange(ne) + 0.5) / ne * (np.pi / 2) - np.pi / 4
    A, B = np.meshgrid(np.tan(a), np.tan(a), indexing="ij")
    A, B = A.ravel(), B.ravel()
    one = np.ones_like(A)
    faces = [np.stack(f, 1) for f in (
        (one, A, B), (-one, A, B), (A, one, B), (A, -one, B), (A, B, one), (A, B, -one))]
    return normalize(np.concatenate(faces))


def latlon(nlat, nlon):
    lat = (np.arange(nlat) + 0.5) / nlat * np.pi - np.pi / 2
    lon = (np.arange(nlon) + 0.5) / nlon * 2 * np.pi
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    LA, LO = LA.ravel(), LO.ravel()
    return np.stack([np.cos(LA) * np.cos(LO), np.cos(LA) * np.sin(LO), np.sin(LA)], 1)


def icosahedral(level):
    t = (1 + 5 ** 0.5) / 2
    v = normalize(np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                            [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float))
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
         (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
         (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = list(v)
    for _ in range(level):
        cache, nf = {}, []
        def mid(i, j):
            k = (min(i, j), max(i, j))
            if k not in cache:
                verts.append(normalize(verts[i] + verts[j]))
                cache[k] = len(verts) - 1
            return cache[k]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return np.array(verts)


def jittered(n, seed, amp=0.35):
    """Fibonacci points perturbed by a fraction of the local spacing."""
    rng = np.random.default_rng(seed)
    p = fibonacci(n)
    h = np.sqrt(FOUR_PI / n)
    return normalize(p + amp * h * rng.standard_normal(p.shape))


def variable_resolution(n, center=(1.0, 0.0, 0.0), ratio=4.0, seed=0):
    """Points refined by roughly 'ratio' in linear spacing near 'center'."""
    rng = np.random.default_rng(seed)
    c = normalize(np.asarray(center, float))
    pts = []
    while len(pts) < n:
        q = normalize(rng.standard_normal((4 * n, 3)))
        d = np.arccos(np.clip(q @ c, -1, 1))
        dens = 1.0 + (ratio ** 2 - 1.0) * np.exp(-(d / 0.6) ** 2)
        keep = rng.random(len(q)) < dens / ratio ** 2
        pts.extend(q[keep])
    pts = np.array(pts[:n])
    # a few Lloyd sweeps with sampled points to regularize
    samp = normalize(rng.standard_normal((40 * n, 3)))
    ds = np.arccos(np.clip(samp @ c, -1, 1))
    ws = 1.0 + (ratio ** 2 - 1.0) * np.exp(-(ds / 0.6) ** 2)
    for _ in range(8):
        lab = cKDTree(pts).query(samp)[1]
        acc = np.zeros_like(pts)
        np.add.at(acc, lab, samp * ws[:, None])
        cnt = np.bincount(lab, weights=ws, minlength=len(pts))
        ok = cnt > 0
        pts[ok] = normalize(acc[ok] / cnt[ok, None])
    return pts


def tangent_basis(c):
    c = normalize(c)
    ref = np.where(np.abs(c[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    e1 = normalize(np.cross(ref, c))
    e2 = np.cross(c, e1)
    return e1, e2


# ---------------------------------------------------------------- quadrature
class Quadrature:
    def __init__(self, n=2 ** 22):
        self.p = fibonacci(n)
        self.w = FOUR_PI / n
        self.n = n


class Mesh:
    """Voronoi mesh of generators; cell membership of quadrature points."""

    def __init__(self, gens, quad, name=""):
        self.g = normalize(np.asarray(gens, float))
        self.n = len(self.g)
        self.name = name
        self.tree = cKDTree(self.g)
        self.cell = self.tree.query(quad.p, workers=-1)[1]
        cnt = np.bincount(self.cell, minlength=self.n)
        if np.any(cnt == 0):
            raise ValueError(f"{name}: {np.sum(cnt == 0)} cells received no quadrature points")
        self.area = cnt * quad.w
        acc = np.zeros((self.n, 3))
        np.add.at(acc, self.cell, quad.p)
        self.centroid = acc / cnt[:, None]          # mean of p over the cell (not normalized)
        self.e1, self.e2 = tangent_basis(self.centroid)
        self.quad = quad

    def averages(self, fvals):
        return np.bincount(self.cell, weights=fvals, minlength=self.n) * self.quad.w / self.area

    def gradient_operator(self, k=8):
        """Least squares tangent gradient from k nearest cell averages: returns G1, G2."""
        _, nb = cKDTree(self.centroid).query(self.centroid, k + 1)
        nb = nb[:, 1:]
        d = self.centroid[nb] - self.centroid[:, None, :]
        d1 = np.einsum("ikj,ij->ik", d, self.e1)
        d2 = np.einsum("ikj,ij->ik", d, self.e2)
        M = np.stack([np.stack([(d1 * d1).sum(1), (d1 * d2).sum(1)], -1),
                      np.stack([(d1 * d2).sum(1), (d2 * d2).sum(1)], -1)], -2)
        Minv = np.linalg.inv(M)
        c1 = Minv[:, 0, 0, None] * d1 + Minv[:, 0, 1, None] * d2   # coeff on (x_n - x_s)
        c2 = Minv[:, 1, 0, None] * d1 + Minv[:, 1, 1, None] * d2
        rows = np.repeat(np.arange(self.n), k)
        G = []
        for c in (c1, c2):
            Gk = sp.csr_matrix((c.ravel(), (rows, nb.ravel())), shape=(self.n, self.n))
            Gk = Gk - sp.diags(np.asarray(Gk.sum(1)).ravel())
            G.append(Gk.tocsr())
        self.nbrs = nb
        return G


class Pair:
    """Overlap data between a source and a target mesh on the shared quadrature."""

    def __init__(self, src, tgt):
        q = src.quad
        self.src, self.tgt = src, tgt
        S, T = src.cell, tgt.cell
        self.A = sp.csr_matrix((np.full(q.n, q.w), (T, S)), shape=(tgt.n, src.n))
        self.A.sum_duplicates()
        # areas from the same counts: a_t = row sums, a_s = column sums
        self.at, self.as_ = tgt.area, src.area
        self.R1 = sp.diags(1.0 / self.at) @ self.A
        # second order linear reconstruction map
        off = q.p - src.centroid[S]
        o1 = np.einsum("ij,ij->i", off, src.e1[S]) * q.w
        o2 = np.einsum("ij,ij->i", off, src.e2[S]) * q.w
        D1 = sp.csr_matrix((o1, (T, S)), shape=(tgt.n, src.n))
        D2 = sp.csr_matrix((o2, (T, S)), shape=(tgt.n, src.n))
        G1, G2 = src.gradient_operator()
        self.G1, self.G2 = G1, G2
        self.R2 = (self.R1 + sp.diags(1.0 / self.at) @ (D1 @ G1 + D2 @ G2)).tocsr()
        self.R2.eliminate_zeros()

    def bounds(self, x, extended=False):
        """Local min and max of source values over cells overlapping each target cell.
        extended=True also includes the k nearest neighbors of those source cells."""
        A = self.A
        if extended:
            nb = self.src.nbrs
            xl = np.minimum(x, x[nb].min(1))
            xh = np.maximum(x, x[nb].max(1))
        else:
            xl = xh = x
        lo = np.minimum.reduceat(xl[A.indices], A.indptr[:-1])
        hi = np.maximum.reduceat(xh[A.indices], A.indptr[:-1])
        return lo, hi


# --------------------------------------------------------------------- CAAS
def caas(y, lo, hi, w, mass):
    """Clip and assured sum: clip to [lo, hi], then restore sum(w*y) = mass by
    adding to cells in proportion to their remaining capacity."""
    yc = np.clip(y, lo, hi)
    dm = mass - np.dot(w, yc)
    if dm > 0:
        cap = w * (hi - yc)
    else:
        cap = w * (yc - lo)
    tot = cap.sum()
    if tot <= 0:
        return yc
    frac = min(1.0, abs(dm) / tot)
    return yc + np.sign(dm) * frac * cap / w


# ------------------------------------------------------------------- fields
def random_rotation(rng):
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def latlon_of(p):
    return np.arcsin(np.clip(p[:, 2], -1, 1)), np.arctan2(p[:, 1], p[:, 0])


def gc_dist(p, c):
    return np.arccos(np.clip(p @ normalize(np.asarray(c, float)), -1, 1))


def field_Y2_2(p):
    th, la = latlon_of(p)
    return 2.0 + np.cos(th) ** 2 * np.cos(2 * la)


def field_Y16_32(p):
    th, la = latlon_of(p)
    return 2.0 + np.sin(2 * th) ** 16 * np.cos(16 * la)


def field_bell(p, c=(0.6, 0.5, 0.62), R=0.5):
    """Cosine bell on a 0.1 background (my definition, smooth, C1)."""
    r = gc_dist(p, c)
    return 0.1 + 0.9 * np.where(r < R, 0.5 * (1 + np.cos(np.pi * r / R)), 0.0)


def field_disk(p, c=(-0.3, 0.8, 0.5), R=0.45):
    """Discontinuous disk on a 0.1 background (my definition)."""
    return np.where(gc_dist(p, c) < R, 1.0, 0.1)


TEST_FIELDS = {"Y2_2": field_Y2_2, "Y16_32": field_Y16_32, "bell": field_bell, "disk": field_disk}


def random_field(rng):
    """Training fields: random sums of Gaussian bumps, sometimes with caps (discontinuities)."""
    nb = rng.integers(2, 7)
    cs = normalize(rng.standard_normal((nb, 3)))
    ws = rng.uniform(0.12, 0.7, nb)
    amps = rng.uniform(-1, 1, nb)
    lin = rng.standard_normal(3) * 0.3
    ncap = rng.integers(0, 3)
    caps = [(normalize(rng.standard_normal(3)), rng.uniform(0.2, 0.7), rng.uniform(-1, 1)) for _ in range(ncap)]
    def f(p):
        v = p @ lin
        for c, w, a in zip(cs, ws, amps):
            v = v + a * np.exp(-(gc_dist(p, c) / w) ** 2)
        for c, r, a in caps:
            v = v + a * (gc_dist(p, c) < r)
        return v
    return f


# ------------------------------------------------------------------ metrics
def metrics(y, ref, at, x, as_):
    """Normalized errors in the style of Ullrich and Taylor (2015), plus
    conservation and global extrema checks against the source data."""
    e = y - ref
    L1 = np.sum(at * np.abs(e)) / np.sum(at * np.abs(ref))
    L2 = np.sqrt(np.sum(at * e * e) / np.sum(at * ref * ref))
    Linf = np.max(np.abs(e)) / np.max(np.abs(ref))
    cons = abs(np.dot(at, y) - np.dot(as_, x)) / abs(np.dot(as_, x))
    rng_ = x.max() - x.min()
    over = max(0.0, y.max() - x.max()) / rng_
    under = max(0.0, x.min() - y.min()) / rng_
    return dict(L1=L1, L2=L2, Linf=Linf, cons=cons, overshoot=over, undershoot=under)
