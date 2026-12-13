"""Unstructured spherical meshes with exact overlaps (unit sphere).

Source: equiangular gnomonic cubed sphere (ne x ne cells per face), great circle edges.
Target: Voronoi mesh of a subdivided icosahedron (MPAS like), great circle edges.
Overlaps: convex spherical polygons clipped exactly in a gnomonic projection (great circles map to
straight lines), areas by the exact spherical triangle formula, first moments by the vector area formula.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import SphericalVoronoi, ConvexHull, cKDTree


def _norm(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def tri_area(a, b, c):
    num = np.abs(np.einsum("...i,...i", a, np.cross(b, c)))
    den = 1 + np.einsum("...i,...i", a, b) + np.einsum("...i,...i", b, c) + np.einsum("...i,...i", c, a)
    return 2 * np.arctan2(num, den)


def poly_area(P):
    return float(np.sum(tri_area(P[0], P[1:-1], P[2:]))) if len(P) >= 3 else 0.0


def poly_moment(P):
    """Exact integral of the position vector over a CCW spherical polygon: 1/2 sum theta_i n_i."""
    a, b = P, np.roll(P, -1, axis=0)
    cr = np.cross(a, b); s = np.linalg.norm(cr, axis=1)
    th = np.arctan2(s, np.einsum("ij,ij->i", a, b))
    ok = s > 0
    return 0.5 * np.sum((cr[ok] / s[ok, None]) * th[ok, None], axis=0)


def _orient_ccw(P):
    c = P.mean(0)
    if np.dot(np.cross(P[1] - P[0], P[2] - P[0]), c) < 0:
        return P[::-1].copy()
    return P


class Mesh:
    def __init__(self, polys, name):
        self.name = name
        self.polys = [_orient_ccw(np.asarray(p, float)) for p in polys]
        self.n = len(self.polys)
        self.area = np.array([poly_area(p) for p in self.polys])
        self.moment = np.array([poly_moment(p) for p in self.polys])
        self.cent3 = self.moment / self.area[:, None]               # exact centroid (inside the ball)
        self.center = _norm(self.cent3)                              # on the sphere
        self.radius = np.array([np.max(np.arccos(np.clip(p @ c, -1, 1))) for p, c in zip(self.polys, self.center)])
        self.mu = self.center[:, 2]
        self.lat = np.arcsin(np.clip(self.mu, -1, 1))
        self.lon = np.arctan2(self.center[:, 1], self.center[:, 0]) % (2 * np.pi)


def cubed_sphere(ne):
    t = np.tan(np.linspace(-np.pi / 4, np.pi / 4, ne + 1))
    faces = [lambda a, b: np.stack([np.ones_like(a), a, b], -1), lambda a, b: np.stack([-a, np.ones_like(a), b], -1),
             lambda a, b: np.stack([-np.ones_like(a), -a, b], -1), lambda a, b: np.stack([a, -np.ones_like(a), b], -1),
             lambda a, b: np.stack([-b, a, np.ones_like(a)], -1), lambda a, b: np.stack([b, a, -np.ones_like(a)], -1)]
    A, B = np.meshgrid(t, t, indexing="ij")
    polys = []
    for f in faces:
        V = _norm(f(A, B))
        for i in range(ne):
            for j in range(ne):
                polys.append(np.array([V[i, j], V[i + 1, j], V[i + 1, j + 1], V[i, j + 1]]))
    return Mesh(polys, f"cubed sphere ne{ne}")


def icosa_points(level):
    p = (1 + 5 ** 0.5) / 2
    V = [(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p), (0, -1, -p), (0, 1, -p),
         (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)]
    V = list(map(tuple, _norm(np.array(V, float))))
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    for _ in range(level):
        cache, newF, V = {}, [], list(V)
        def mid(i, j):
            k = (min(i, j), max(i, j))
            if k not in cache:
                m = _norm(np.array(V[i]) + np.array(V[j])); V.append(tuple(m)); cache[k] = len(V) - 1
            return cache[k]
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            newF += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = newF
    return np.array(V)


def voronoi_mesh(level):
    pts = icosa_points(level)
    sv = SphericalVoronoi(pts, radius=1.0, center=np.zeros(3))
    sv.sort_vertices_of_regions()
    polys = [sv.vertices[r] for r in sv.regions]
    m = Mesh(polys, f"icosahedral Voronoi level {level}")
    hull = ConvexHull(pts)                                           # Delaunay edges = Voronoi neighbours
    e = set()
    for s in hull.simplices:
        for i in range(3):
            a, b = s[i], s[(i + 1) % 3]; e.add((min(a, b), max(a, b)))
    m.edges = np.array(sorted(e))
    return m


# --------------------------------------------------------------------- clipping
def _gnomonic_basis(c):
    e1 = np.cross([0.0, 0.0, 1.0], c)
    if np.linalg.norm(e1) < 1e-8:
        e1 = np.cross([1.0, 0.0, 0.0], c)
    e1 /= np.linalg.norm(e1); e2 = np.cross(c, e1)
    return e1, e2


def _clip(subject, clipper):
    """Sutherland Hodgman, both convex and CCW in the plane."""
    out = subject
    for i in range(len(clipper)):
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]
        if len(out) == 0:
            break
        inp, out = out, []
        side = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            sp_, sq = side(p), side(q)
            if sp_ >= 0:
                out.append(p)
            if sp_ * sq < 0:
                t = sp_ / (sp_ - sq)
                out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def overlaps(S, T):
    """Return sparse O (|S_i cap T_j|), and the overlap first moments M (dict of (i,j) -> vector)."""
    treeS = cKDTree(S.center)
    rows, cols, vals, mom = [], [], [], []
    rmax = S.radius.max()
    for j in range(T.n):
        cand = treeS.query_ball_point(T.center[j], 2 * np.sin(0.5 * (rmax + T.radius[j])) * 1.0001)
        for i in cand:
            c = _norm(S.center[i] + T.center[j]); e1, e2 = _gnomonic_basis(c)
            proj = lambda P: [(float(p @ e1 / (p @ c)), float(p @ e2 / (p @ c))) for p in P]
            poly = _clip(proj(S.polys[i]), proj(T.polys[j]))
            if len(poly) < 3:
                continue
            Q = _norm(np.array([c + x * e1 + y * e2 for x, y in poly]))
            a = poly_area(Q)
            if a <= 1e-15:
                continue
            rows.append(i); cols.append(j); vals.append(a); mom.append(poly_moment(Q))
    O = sp.csr_matrix((vals, (rows, cols)), shape=(S.n, T.n))
    Mom = np.array(mom)
    return O, (np.array(rows), np.array(cols), Mom)


# --------------------------------------------------------------------- operators
class UTransfer:
    def __init__(self, S, T, O, moms, factor=True):
        self.S, self.T, self.O = S, T, O
        self.W = (sp.diags(1 / T.area) @ O.T).tocsr()
        self.A = (sp.diags(1 / S.area) @ O).tocsr()
        G = (self.A @ sp.diags(1 / T.area) @ self.A.T).tocsc()
        self.G = G
        self.lu = spla.splu(G) if factor else None
        self.AtD = (sp.diags(1 / T.area) @ self.A.T).tocsr()
        self.rows, self.cols, self.mom = np.array(moms[0]), np.array(moms[1]), np.array(moms[2])
        self.ovarea = np.asarray(O[self.rows, self.cols]).ravel()
        self._fv2_setup()

    def project(self, z, x):
        """z: [n] or [n, k]; x: [m] or [m, k]."""
        r = x - self.A @ z
        return z + self.AtD @ self.lu.solve(r)

    # ---- second order: least squares gradient (tangent), Barth Jespersen limiter, exact overlap moments
    def _fv2_setup(self):
        S = self.S
        # vertex sharing neighbours
        keyed = {}
        for i, P in enumerate(S.polys):
            for v in np.round(P, 10):
                keyed.setdefault(tuple(v), set()).add(i)
        nb = [set() for _ in range(S.n)]
        for cells in keyed.values():
            for i in cells:
                nb[i] |= cells - {i}
        self.nb = [np.array(sorted(s)) for s in nb]
        self.lsq = []
        for i in range(S.n):
            c = S.cent3[i]; e1, e2 = _gnomonic_basis(S.center[i])
            d = S.cent3[self.nb[i]] - c
            Dm = np.stack([d @ e1, d @ e2], 1)
            pinv = np.linalg.pinv(Dm)                                 # 2 x k
            self.lsq.append((pinv, e1, e2))
        self.vert_off = [P - S.cent3[i] for i, P in enumerate(S.polys)]
        # overlap centroid offsets relative to source centroids
        self.ov_off = self.mom / self.ovarea[:, None] - S.cent3[self.rows]

    def fv2(self, x, limit=True):
        S = self.S
        g = np.zeros((S.n, 3))
        for i in range(S.n):
            pinv, e1, e2 = self.lsq[i]
            gt = pinv @ (x[self.nb[i]] - x[i])
            g[i] = gt[0] * e1 + gt[1] * e2
        if limit:
            for i in range(S.n):
                vals = self.vert_off[i] @ g[i]
                lo, hi = x[self.nb[i]].min() - x[i], x[self.nb[i]].max() - x[i]
                phi = 1.0
                for dv in vals:
                    if dv > 1e-15:
                        phi = min(phi, max(hi, 0) / dv)
                    elif dv < -1e-15:
                        phi = min(phi, min(lo, 0) / dv)
                g[i] *= max(phi, 0.0)
        val = x[self.rows] + np.einsum("ij,ij->i", g[self.rows], self.ov_off)
        Y = np.bincount(self.cols, weights=self.ovarea * val, minlength=self.T.n) / self.T.area
        return Y


def linear_interp_matrix(S, T):
    """Barycentric (linear) interpolation from source centres to target centres on the Delaunay triangulation."""
    hull = ConvexHull(S.center)
    tri = hull.simplices
    tc = _norm(S.center[tri].mean(1))
    tree = cKDTree(tc)
    rows, cols, vals = [], [], []
    _, cand = tree.query(T.center, k=12)
    for j in range(T.n):
        p = T.center[j]
        for t in cand[j]:
            a, b, c = S.center[tri[t]]
            M = np.stack([a, b, c], 1)
            w = np.linalg.solve(M, p)                                # ray barycentrics
            if np.all(w >= -1e-12):
                w = w / w.sum()
                rows += [j] * 3; cols += list(tri[t]); vals += list(w)
                break
        else:
            raise RuntimeError("no containing triangle")
    return sp.csr_matrix((vals, (rows, cols)), shape=(T.n, S.n))


# --------------------------------------------------------------------- quadrature averages of gridded truth
def _dunavant4():
    a1, b1, w1 = 0.445948490915965, 0.108103018168070, 0.223381589678011
    a2, b2, w2 = 0.091576213509771, 0.816847572980459, 0.109951743655322
    L = [(a1, a1, b1), (a1, b1, a1), (b1, a1, a1), (a2, a2, b2), (a2, b2, a2), (b2, a2, a2)]
    return np.array(L), np.array([w1] * 3 + [w2] * 3)


def averaging_matrix(M, nlat, nlon, refine=1):
    """Sparse matrix mapping a field on an nlat x nlon equiangular grid (poles included) to cell averages."""
    L, w = _dunavant4()
    lat_g = np.linspace(np.pi / 2, -np.pi / 2, nlat); dlat = np.pi / (nlat - 1); dlon = 2 * np.pi / nlon
    rows, cols, vals = [], [], []
    for k, P in enumerate(M.polys):
        tris = [(P[0], P[i], P[i + 1]) for i in range(1, len(P) - 1)]
        for _ in range(refine):
            new = []
            for a, b, c in tris:
                ab, bc, ca = _norm(a + b), _norm(b + c), _norm(c + a)
                new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
            tris = new
        A = np.array([t[0] for t in tris]); B = np.array([t[1] for t in tris]); C = np.array([t[2] for t in tris])
        area = tri_area(A, B, C)
        pts = _norm(L[None, :, 0, None] * A[:, None] + L[None, :, 1, None] * B[:, None] + L[None, :, 2, None] * C[:, None])
        wt = (area[:, None] * w[None, :]).ravel(); wt /= wt.sum()
        pts = pts.reshape(-1, 3)
        lat = np.arcsin(np.clip(pts[:, 2], -1, 1)); lon = np.arctan2(pts[:, 1], pts[:, 0]) % (2 * np.pi)
        fi = (np.pi / 2 - lat) / dlat; i0 = np.clip(np.floor(fi).astype(int), 0, nlat - 2); ti = fi - i0
        fj = lon / dlon; j0 = np.floor(fj).astype(int) % nlon; tj = fj - np.floor(fj); j1 = (j0 + 1) % nlon
        for ii, jj, ww in [(i0, j0, (1 - ti) * (1 - tj)), (i0 + 1, j0, ti * (1 - tj)), (i0, j1, (1 - ti) * tj), (i0 + 1, j1, ti * tj)]:
            rows.append(np.full(len(wt), k)); cols.append(ii * nlon + jj); vals.append(wt * ww)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(M.n, nlat * nlon))


def build_fv2_fast(U):
    """Vectorized FV2: sparse gradient operators and padded neighbour and vertex arrays."""
    S = U.S
    rows, cols, gx, gy, gz = [], [], [], [], []
    for i in range(S.n):
        pinv, e1, e2 = U.lsq[i]
        cvec = pinv[0][:, None] * e1[None] + pinv[1][:, None] * e2[None]      # k x 3
        for k, j in enumerate(U.nb[i]):
            rows += [i, i]; cols += [j, i]
            gx += [cvec[k, 0], -cvec[k, 0]]; gy += [cvec[k, 1], -cvec[k, 1]]; gz += [cvec[k, 2], -cvec[k, 2]]
    U.Gop = [sp.csr_matrix((v, (rows, cols)), shape=(S.n, S.n)) for v in (gx, gy, gz)]
    kmax = max(len(n) for n in U.nb)
    U.nbpad = np.array([np.pad(n, (0, kmax - len(n)), mode="edge") for n in U.nb])
    vmax = max(len(v) for v in U.vert_off)
    U.vpad = np.array([np.pad(v, ((0, vmax - len(v)), (0, 0)), mode="edge") for v in U.vert_off])


def fv2_fast(U, x, limit=True):
    """x: [m] or [m, k] (k fields)."""
    X = x if x.ndim == 2 else x[:, None]
    g = np.stack([Gm @ X for Gm in U.Gop], -1)                               # m, k, 3
    if limit:
        nbv = X[U.nbpad]                                                      # m, kmax, k
        hi = np.maximum(nbv.max(1) - X, 0); lo = np.minimum(nbv.min(1) - X, 0)
        dv = np.einsum("mvd,mkd->mvk", U.vpad, g)                             # m, v, k
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(dv > 1e-15, hi[:, None] / dv, np.where(dv < -1e-15, lo[:, None] / dv, np.inf))
        phi = np.clip(r.min(1), 0, 1)
        g = g * phi[..., None]
    val = X[U.rows] + np.einsum("pkd,pd->pk", g[U.rows], U.ov_off)
    Y = np.zeros((U.T.n, X.shape[1]))
    np.add.at(Y, U.cols, U.ovarea[:, None] * val)
    Y /= U.T.area[:, None]
    return Y if x.ndim == 2 else Y[:, 0]
