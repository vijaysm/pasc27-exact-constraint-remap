"""Analytic fields and exact cell averages on structured and unstructured meshes (unit sphere).

Scalar remapping tests (classical convergence):
  Y22      f = 2 + cos^2(lat) cos(2 lon)                    smooth, low frequency
  Y16_32   f = 2 + sin^16(2 lat) cos(16 lon)                smooth, high frequency
  hills    two Gaussian hills, h_max 0.95, b 5, centres (5pi/6, 0), (7pi/6, 0)
  cap      discontinuous: 1 inside a cap of radius pi/4 at (pi, pi/6), 0.1 outside
Analytic flow states (h, u, v) for the learned models, never seen in training:
  TC2      Williamson et al. test case 2, steady geostrophic flow, alpha = pi/4
  RH4      Williamson et al. test case 6, wavenumber 4 Rossby Haurwitz wave
Three bulk fluxes evaluated from states: sensible heat (linear in Ta), evaporation (Bolton
saturation humidity, exponential in Ta), and cubic wind (|U|^3).
"""
import numpy as np

A_EARTH, OMEGA, G = 6.37122e6, 7.292e-5, 9.80616


def xyz(lat, lon):
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def latlon(p):
    return np.arcsin(np.clip(p[..., 2], -1, 1)), np.arctan2(p[..., 1], p[..., 0]) % (2 * np.pi)


# ------------------------------------------------------------------ scalar tests
def scalar(name, lat, lon):
    if name == "Y22":
        return 2 + np.cos(lat) ** 2 * np.cos(2 * lon)
    if name == "Y16_32":
        return 2 + np.sin(2 * lat) ** 16 * np.cos(16 * lon)
    if name == "hills":
        p = xyz(lat, lon)
        c1, c2 = xyz(0.0, 5 * np.pi / 6), xyz(0.0, 7 * np.pi / 6)
        return 0.95 * (np.exp(-5 * np.sum((p - c1) ** 2, -1)) + np.exp(-5 * np.sum((p - c2) ** 2, -1)))
    if name == "cap":
        p = xyz(lat, lon); c = xyz(np.pi / 6, np.pi)
        return np.where(np.arccos(np.clip(np.sum(p * c, -1), -1, 1)) < np.pi / 4, 1.0, 0.1)
    raise ValueError(name)


SCALARS = ["Y22", "Y16_32", "hills", "cap"]


# ------------------------------------------------------------------ analytic states
def state(name, lat, lon):
    a, Om = A_EARTH, OMEGA
    if name == "TC2":
        al = np.pi / 4; u0 = 2 * np.pi * a / (12 * 86400.0); gh0 = 2.94e4
        u = u0 * (np.cos(lat) * np.cos(al) + np.cos(lon) * np.sin(lat) * np.sin(al))
        v = -u0 * np.sin(lon) * np.sin(al)
        gh = gh0 - (a * Om * u0 + u0 ** 2 / 2) * (-np.cos(lon) * np.cos(lat) * np.sin(al) + np.sin(lat) * np.cos(al)) ** 2
        return np.stack([gh / G, u, v])
    if name == "RH4":
        w = K = 7.848e-6; R = 4; h0 = 8000.0; c = np.cos(lat); s = np.sin(lat)
        u = a * w * c + a * K * c ** (R - 1) * (R * s ** 2 - c ** 2) * np.cos(R * lon)
        v = -a * K * R * c ** (R - 1) * s * np.sin(R * lon)
        with np.errstate(divide="ignore", invalid="ignore"):
            cm2 = np.where(c > 1e-12, c ** -2, 0.0)
        Afun = w / 2 * (2 * Om + w) * c ** 2 + K ** 2 / 4 * c ** (2 * R) * ((R + 1) * c ** 2 + (2 * R ** 2 - R - 2) - 2 * R ** 2 * cm2)
        Bfun = 2 * (Om + w) * K / ((R + 1) * (R + 2)) * c ** R * ((R ** 2 + 2 * R + 2) - (R + 1) ** 2 * c ** 2)
        Cfun = K ** 2 / 4 * c ** (2 * R) * ((R + 1) * c ** 2 - (R + 2))
        h = h0 + a ** 2 / G * (Afun + Bfun * np.cos(R * lon) + Cfun * np.cos(2 * R * lon))
        return np.stack([h, u, v])
    raise ValueError(name)


STATES = ["TC2", "RH4"]


def rescale_state(S, stats, area):
    """Map an analytic state to the amplitude range of the training data: h to the training mean and
    standard deviation, winds to the training standard deviation. Shapes are unchanged."""
    w = area / area.sum()
    hm = np.sum(w * S[0]); hs = np.sqrt(np.sum(w * (S[0] - hm) ** 2))
    us = np.sqrt(np.sum(w * (S[1] ** 2 + S[2] ** 2)) / 2)
    return np.stack([stats["h_mean"] + (S[0] - hm) * stats["h_std"] / hs, S[1] * stats["uv_std"] / us, S[2] * stats["uv_std"] / us]), \
        {"h_mean": hm, "h_std": hs, "uv_std": us}


# ------------------------------------------------------------------ fluxes
def fluxes3(h, u, v, mu):
    speed = np.sqrt(u ** 2 + v ** 2 + 1.0)
    ta = 288.0 + 0.05 * (h - 1.0e4)
    to = 300.0 - 30.0 * mu ** 2
    shf = 1.45 * speed * (ta - to)
    qs = lambda T: 3.8e-3 * np.exp(17.67 * (T - 273.15) / (T - 29.65))     # Bolton (1980), kg/kg at 1000 hPa
    evap = 1.2 * 1.2e-3 * 2.5e6 * speed * (qs(to) - 0.8 * qs(ta))           # latent heat flux, W m-2
    cube = speed ** 3
    return {"shf": shf, "lhf": evap, "u3": cube}


# ------------------------------------------------------------------ exact averages
def gl(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1), 0.5 * w


def structured_points(grid, nq=4):
    """Tensor Gauss points per lat-lon cell in (mu, lam) (exact area measure). Returns lat, lon [nlat, nlon, nq*nq], weights."""
    t, w = gl(nq)
    mu = grid.mu_lo[:, None] + grid.dmu[:, None] * t[None]                            # nlat, nq
    lam = (grid.lam_c[:, None] - grid.dlam / 2) + grid.dlam * t[None]                 # nlon, nq
    LAT = np.arcsin(np.clip(mu, -1, 1))[:, None, :, None] * np.ones((1, grid.nlon, 1, nq))
    LON = lam[None, :, None, :] * np.ones((grid.nlat, 1, nq, 1))
    W = (w[:, None] * w[None, :]).ravel()
    return LAT.reshape(grid.nlat, grid.nlon, -1), LON.reshape(grid.nlat, grid.nlon, -1), W


def structured_avg(grid, fun, nq=4, rows=64):
    t, w = gl(nq); W = (w[:, None] * w[None, :]).ravel()
    out = []
    for r0 in range(0, grid.nlat, rows):
        r1 = min(grid.nlat, r0 + rows)
        mu = grid.mu_lo[r0:r1, None] + grid.dmu[r0:r1, None] * t[None]
        lam = (grid.lam_c[:, None] - grid.dlam / 2) + grid.dlam * t[None]
        LAT = (np.arcsin(np.clip(mu, -1, 1))[:, None, :, None] * np.ones((1, grid.nlon, 1, nq))).reshape(r1 - r0, grid.nlon, -1)
        LON = (lam[None, :, None, :] * np.ones((r1 - r0, 1, nq, 1))).reshape(r1 - r0, grid.nlon, -1)
        out.append(np.tensordot(fun(LAT, LON), W, axes=([-1], [0])))
    return np.concatenate(out, axis=-2)


def _dunavant4():
    a1, b1, w1 = 0.445948490915965, 0.108103018168070, 0.223381589678011
    a2, b2, w2 = 0.091576213509771, 0.816847572980459, 0.109951743655322
    return np.array([(a1, a1, b1), (a1, b1, a1), (b1, a1, a1), (a2, a2, b2), (a2, b2, a2), (b2, a2, a2)]), np.array([w1] * 3 + [w2] * 3)


def unstructured_avg(mesh, fun, refine=1, chunk=400000):
    """Cell averages by a degree 4 rule on fan triangles (optionally refined) of each convex cell."""
    from umesh import tri_area, _norm
    L, w = _dunavant4()
    A, B, C, cell = [], [], [], []
    for k, P in enumerate(mesh.polys):
        m = len(P) - 2
        A.append(np.repeat(P[:1], m, 0)); B.append(P[1:-1]); C.append(P[2:]); cell.append(np.full(m, k))
    A, B, C, cell = np.concatenate(A), np.concatenate(B), np.concatenate(C), np.concatenate(cell)
    for _ in range(refine):
        ab, bc, ca = _norm(A + B), _norm(B + C), _norm(C + A)
        A, B, C = np.concatenate([A, B, C, ab]), np.concatenate([ab, bc, ca, bc]), np.concatenate([ca, ab, bc, ca])
        cell = np.tile(cell, 4)
    out, wsum = None, np.zeros(mesh.n)
    for s in range(0, len(A), chunk):
        a, b, c, cl = A[s:s + chunk], B[s:s + chunk], C[s:s + chunk], cell[s:s + chunk]
        ar = tri_area(a, b, c)
        pts = _norm(L[None, :, 0, None] * a[:, None] + L[None, :, 1, None] * b[:, None] + L[None, :, 2, None] * c[:, None])
        lat, lon = latlon(pts)
        F = fun(lat, lon)                                                              # [..., ntri, 6]
        contrib = np.tensordot(F, w, axes=([-1], [0])) * ar                            # [..., ntri]
        if out is None:
            out = np.zeros(F.shape[:-2] + (mesh.n,))
        for idx in np.ndindex(*F.shape[:-2]):
            out[idx] += np.bincount(cl, weights=contrib[idx], minlength=mesh.n)
        wsum += np.bincount(cl, weights=ar, minlength=mesh.n)
    return out / wsum
