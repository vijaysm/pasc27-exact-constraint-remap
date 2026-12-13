"""Mesh builders, extra fields and a general evaluation of the classical maps and of Designs 1 and 2
(zero shot: networks trained only on the Voronoi training meshes of Testbed A) on any coarse to fine
pair of convex spherical polygon meshes with exact overlaps (umesh.overlaps of Testbed B).

Used by exp_topology.py (one learned operator across source and target cell types) and
exp_masked.py (target culled by a land mask)."""
import os, time, pickle
import numpy as np
from common_v3 import *
import design1 as D1
import design2 as D2

NETS = os.path.join(HERE, "nets")


# ------------------------------------------------------------------ meshes
def latlon_mesh(nlat, nlon, offset=0.0):
    """Native latitude longitude cells as convex spherical polygons with great circle edges between the
    cell corners (cells touching a pole are triangles). offset shifts the longitudes by a fraction of a cell.
    Note: true latitude lines are small circles; the great circle edges differ from them by O(dlon^2)."""
    lat = np.linspace(-np.pi / 2, np.pi / 2, nlat + 1)
    lon = (np.arange(nlon + 1) + offset) * 2 * np.pi / nlon
    xyz = lambda la, lo: np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    polys = []
    for i in range(nlat):
        for j in range(nlon):
            P = [xyz(lat[i], lon[j]), xyz(lat[i], lon[j + 1]), xyz(lat[i + 1], lon[j + 1]), xyz(lat[i + 1], lon[j])]
            if i == 0:
                P = [P[0], P[2], P[3]]
            elif i == nlat - 1:
                P = [P[0], P[1], P[2]]
            polys.append(np.array(P))
    from umesh import Mesh
    return Mesh(polys, f"lat lon {nlat}x{nlon}")


def submesh(M, keep):
    from umesh import Mesh
    idx = np.flatnonzero(keep)
    m = Mesh([M.polys[i] for i in idx], M.name + " (masked)")
    return m


def cached_overlaps(tag, S, T):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f"ov_{tag}.pkl")
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    t = time.time(); O, moms = overlaps(S, T)
    print(f"  overlaps {tag}: {O.nnz} in {time.time()-t:.0f}s", flush=True)
    pickle.dump((O, moms), open(f, "wb"))
    return O, moms


# ------------------------------------------------------------------ fields
def vortex(lat, lon, lat0=np.pi / 4, lon0=0.0, t=6.0, rho0=3.0, gamma=5.0):
    """Static snapshot of the deformational vortex of Nair and Jablonowski (2008) at time t (days scaled
    as in their paper), about a pole rotated to (lat0, lon0)."""
    x, y, z = np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)
    p = np.array([np.cos(lat0) * np.cos(lon0), np.cos(lat0) * np.sin(lon0), np.sin(lat0)])
    latp = np.arcsin(np.clip(x * p[0] + y * p[1] + z * p[2], -1, 1))
    e1 = np.cross([0, 0, 1.0], p); e1 /= np.linalg.norm(e1); e2 = np.cross(p, e1)
    lonp = np.arctan2(x * e2[0] + y * e2[1] + z * e2[2], x * e1[0] + y * e1[1] + z * e1[2])
    rho = rho0 * np.cos(latp)
    vt = 1.5 * np.sqrt(3) * np.tanh(rho) / np.cosh(rho) ** 2
    om = np.where(rho > 1e-12, vt / np.maximum(rho, 1e-12), 0.0)
    return 1 - np.tanh(rho / gamma * np.sin(lonp - om * t))


def all_fields(extra=None):
    f = field_funs()
    f["vortex"] = vortex
    if extra:
        f.update(extra)
    return f


# ------------------------------------------------------------------ evaluation
def load_nets():
    d1 = pickle.load(open(os.path.join(NETS, "d1_nets.pkl"), "rb"))
    d2 = {s: pickle.load(open(os.path.join(NETS, f"d2_nets_s{s}.pkl"), "rb")) for s in range(5)
          if os.path.exists(os.path.join(NETS, f"d2_nets_s{s}.pkl"))}
    return d1, d2


def prep(P, x):
    lo, hi = P.bounds(x); loE, hiE = P.bounds(x, extended=True)
    gs = P.R1 @ (P.grad_norm(x) * np.sqrt(P.as_))
    return dict(lo=lo, hi=hi, loE=loE, hiE=hiE, y1=P.R1 @ x, y2=P.R2 @ x, gs=gs, gmin=x.min(), gmax=x.max())



class CandV3(D2.Cand):
    """Design 2 candidate graph with one change. The original rule (source centroids within
    c*(h_t + h_s of the nearest source) of the target centroid) can give a target cell candidates whose total area
    is smaller than its own, when the nearby source cells are much smaller than it, as at the poles of a latitude
    longitude source mapped to an icosahedral Voronoi target; the two polar cells there get no candidate at all,
    and the row and column constraints of the map cannot both hold. For such target cells only, the radius is
    doubled, starting from c*h_t, until the candidates cover at least the area of the target cell. Target cells
    whose candidates already cover their area keep their original candidates, so the graph is unchanged on every
    pair where no cell is deficient. The network weights are unchanged."""
    def __init__(self, src, tgt, c=1.0):
        from scipy.spatial import cKDTree
        super().__init__(src, tgt, c)
        cs, ct = D2.normalize(src.centroid), D2.normalize(tgt.centroid)
        ncand = np.diff(self.indptr)
        cover = np.zeros(tgt.n)
        np.add.at(cover, self.r, src.area[self.s])
        bad = np.flatnonzero(cover < tgt.area)
        self.n_deficient, self.n_empty_rows_v2 = int(bad.size), int((ncand == 0).sum())
        self.n_added = 0
        if bad.size == 0:
            return
        ts = cKDTree(cs); ht = np.sqrt(tgt.area); hs = np.sqrt(src.area)
        extra_r, extra_s = [], []
        for i in bad:
            rad = c * ht[i]
            while True:
                l = np.asarray(ts.query_ball_point(ct[i], rad), int)
                if l.size and src.area[l].sum() >= tgt.area[i]:
                    break
                rad *= 2
            extra_r.append(np.full(l.size, i)); extra_s.append(l)
        r = np.concatenate([self.r] + extra_r); s = np.concatenate([self.s] + extra_s)
        key = np.unique(r.astype(np.int64) * src.n + s)
        self.n_added = int(key.size - self.r.size)
        self.r, self.s = (key // src.n).astype(int), (key % src.n).astype(int)
        self.indptr = np.searchsorted(self.r, np.arange(tgt.n + 1))
        nt_of_s = cKDTree(ct).query(cs)[1]
        d = np.linalg.norm(ct[self.r] - cs[self.s], axis=1)
        dmin_t = np.minimum.reduceat(d, self.indptr[:-1])
        d_s_nearest_t = np.linalg.norm(cs - ct[nt_of_s], axis=1)
        ncand = np.diff(self.indptr)
        h_t, h_s = ht[self.r], hs[self.s]
        self.F = np.stack([d / h_t, d / h_s, np.log(src.area[self.s] / tgt.area[self.r]),
                           d / (dmin_t[self.r] + 1e-3 * h_t), d / (d_s_nearest_t[self.s] + 1e-3 * h_s),
                           d / (h_t + h_s), np.log(ncand[self.r])], 1)


def d2_maps(P, nets_by_seed, src_mass=None):
    """Design 2 maps for pair P. src_mass replaces the source areas in the column constraint
    a_t^T R = src_mass^T (used for a masked target, where only part of each source cell is covered)."""
    c = CandV3(P.src, P.tgt) if os.environ.get("D2_CAND") == "v3" else D2.Cand(P.src, P.tgt)
    if hasattr(c, "n_added"):
        print(f"    candidate graph v3: {c.n_deficient} deficient target cells ({c.n_empty_rows_v2} empty) in the original rule, {c.n_added} edges added", flush=True)
    if src_mass is not None:
        c.as_ = src_mass.copy()
    out = {}
    for s, nets in nets_by_seed.items():
        tb = time.time()
        pA = c.seg_softmax(nets["A"].forward(c.F)[:, 0])
        wA, eA, _ = c.sinkhorn(pA); wB, eB, _ = c.sinkhorn(c.seg_softmax(nets["B"].forward(c.F)[:, 0]))
        wA, wB = c.project(wA), c.project(wB)
        wC = c.project(pA + 0.1 * nets["C"].forward(c.F)[:, 0])
        keep = pA > 0.01
        if isinstance(c, CandV3):
            # v3: a target cell whose candidates all have probability <= 0.01 (many tiny source cells, as at a pole)
            # would get empty 2C bounds; keep all its candidates there instead
            nk = np.add.reduceat(keep.astype(int), c.indptr[:-1])
            keep = keep | (nk == 0)[c.r]
            print(f"    2C bounds: {int((nk == 0).sum())} target cells with no candidate above 0.01, all candidates kept", flush=True)
        out[s] = dict(RA=c.matrix(wA), RB=c.matrix(wB), RC=c.matrix(wC), keep=keep,
                      diag=dict(edges_per_cell=len(c.r) / c.nt, minA=float(wA.min()), minB=float(wB.min()),
                                sinkA=float(eA), sinkB=float(eB), build_s=time.time() - tb))
        print(f"    d2 seed {s}: {out[s]['diag']}", flush=True)
    return c, out


def learned_outputs(P, x, d, d1nets, cand, d2m, mass):
    out = {}
    F, flag = D1.features(P, d)
    for s, net in d1nets.items():
        opt = np.zeros(P.tgt.n, int)
        if flag.any():
            opt[flag] = np.argmax(net.forward(F[flag]), 1)
        out[f"D1 learned limiter s{s}"] = D1.limited(P, x, d, opt)
    for s, m in d2m.items():
        lo = np.minimum.reduceat(np.where(m["keep"], x[cand.s], np.inf), cand.indptr[:-1])
        hi = np.maximum.reduceat(np.where(m["keep"], x[cand.s], -np.inf), cand.indptr[:-1])
        out[f"2A s{s}"] = m["RA"] @ x
        out[f"2B s{s}"] = m["RB"] @ x
        out[f"2C+CAAS s{s}"] = caas(m["RC"] @ x, lo, hi, P.at, mass)
    return out, flag


def record(out, yt, P, x, w, mask_cells=None):
    rec = {}
    for m_, y in out.items():
        e = errs(y, yt, w)
        mt = metrics(y, yt, P.at, x, P.as_)
        e.update(cons=float(mt["cons"]), extrema=float(mt["overshoot"] + mt["undershoot"]))
        if mask_cells is not None and mask_cells.any():
            e["l2_sub"] = errs(y[mask_cells], yt[mask_cells], w[mask_cells] / w[mask_cells].sum())["l2"]
        rec[m_] = e
    return rec
