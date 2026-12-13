"""Diversified truth snapshots (GPU round, experiment 2): families of flows other than the white spectrum random
initial conditions of gen_data.py, integrated with the same torch-harmonics shallow water solver (equiangular
128 x 256, T85, dt 150 s, havg 10 km), stored in the same format (N, 3, 128, 256): h [m], u, v [m/s].

Families (one initial condition per run, spin up, then 8 snapshots 3 h apart, as gen_data.py):
  slope     random vorticity with energy spectrum E(l) ~ l^-p, p ~ U(1, 5) (p = 5 is smooth), nonlinear balance
            height, velocity rescaled to the target root mean square speed (below); spin up 12 h
  rh        Rossby Haurwitz wave, wavenumber R in {1,...,8}, random amplitude and longitude shift, nonlinear
            balance height; spin up 12 h
  geo       solid body flow about a random axis (Williamson case 2 shape, tilt alpha ~ U(0, pi/2), random axis
            longitude), nonlinear balance height for the solver's (unrotated) Coriolis; spin up 12 h
  galewsky  Galewsky barotropic jet with random jet latitude, peak speed and bump position; spin up 3 to 5 days
            so that the instability develops
Velocities (except galewsky) are rescaled to an area weighted root mean square speed U(urms_lo, urms_hi), default
6.5 to 12 m/s, which is the range of the gen_data.py training runs (measured on test.npy: 6.8 to 11.6 m/s per run;
the solver's "mach" argument scales spectral coefficients and is not the Mach number). Galewsky jets keep their peak
speed U(40, 80) m/s, so that family is also an amplitude shift (root mean square speed recorded in the json).
The original random initial conditions have white vorticity coefficients, i.e. E(l) ~ l^-1 roughly, the rough end
of the slope family.
The held out family protocol: train on all families except one, test on the held out family and on the analytic
state of that family (rh -> RH4, geo -> TC2).

Usage: python gen_diverse.py <family> <split> <nruns> <seed> [urms_lo urms_hi]
       writes data/div_<family>_<split>.npy
"""
import sys, time, numpy as np, torch
from torch_harmonics.examples import ShallowWaterSolver

NLAT, NLON, DT, LMAX = 128, 256, 150.0, 85
EVERY, NSNAP = 72, 8                                   # snapshot every 3 h, 8 per run
STEPS_PER_H = 24


def make_solver():
    return ShallowWaterSolver(NLAT, NLON, DT, lmax=LMAX, mmax=LMAX, grid='equiangular').double()


def balanced_spec(s, ugrid, hextra=None):
    """(phi, vort, div) spectra from a velocity grid [2, nlat, nlon] with nonlinear balance (as in the solver's
    Galewsky initial condition): lap(phi) = div((zeta + f) k x u) - lap(|u|^2/2) up to the divergent part."""
    vrtdiv = s.vrtdivspec(ugrid)
    vrtdivgrid = s.spec2grid(vrtdiv)
    tmp = ugrid * (vrtdivgrid + s.coriolis)
    tmpspec = s.vrtdivspec(tmp)
    tmpspec[1] = s.grid2spec(0.5 * torch.sum(ugrid ** 2, dim=0))
    h = s.havg + (hextra if hextra is not None else 0.0)
    phispec = s.invlap * tmpspec[0] - tmpspec[1] + s.grid2spec(s.gravity * h * torch.ones_like(ugrid[0]))
    u = torch.zeros(3, s.lmax, s.mmax, dtype=vrtdiv.dtype, device=ugrid.device)
    u[0] = phispec; u[1:] = vrtdiv
    return torch.tril(u)


def rescale_rms(s, ugrid, urms):
    """Scale a velocity grid to an area weighted root mean square speed urms [m/s]."""
    w = s.quad_weights.reshape(-1, 1) * torch.ones(1, NLON, dtype=ugrid.dtype)
    rms = torch.sqrt(((ugrid ** 2).sum(0) * w).sum() / w.sum())
    return ugrid * (urms / rms)


def ic_slope(s, rng, urms):
    p = rng.uniform(1.0, 5.0)
    l = s.l[:, :1].reshape(-1)                                       # degrees 0..lmax-1
    amp = torch.zeros_like(l); amp[1:] = (l[1:] * (l[1:] + 1)) ** 0.5 * l[1:] ** (-p / 2)   # vort ~ sqrt(l(l+1) E(l)/l)
    coef = torch.tensor(rng.normal(size=(s.lmax, s.mmax)) + 1j * rng.normal(size=(s.lmax, s.mmax)), dtype=torch.complex128)
    coef[:, 0] = coef[:, 0].real
    vspec = torch.tril(coef * amp[:, None] / np.sqrt(2 * l.clamp_min(1)[:, None] + 1))
    vd = torch.zeros(2, s.lmax, s.mmax, dtype=torch.complex128); vd[0] = vspec
    ugrid = s.getuv(vd)
    return balanced_spec(s, rescale_rms(s, ugrid, urms)), {"p": p}


def ic_rh(s, rng, urms):
    R = int(rng.integers(1, 9)); shift = rng.uniform(0, 2 * np.pi)
    lats, lons = torch.meshgrid(s.lats, s.lons, indexing="ij"); a = s.radius
    w = K = 7.848e-6
    c, sn = torch.cos(lats), torch.sin(lats); lo = lons - shift
    u = a * w * c + a * K * c ** (R - 1) * (R * sn ** 2 - c ** 2) * torch.cos(R * lo)
    v = -a * K * R * c ** (R - 1) * sn * torch.sin(R * lo)
    ugrid = rescale_rms(s, torch.stack([u, v]), urms)
    return balanced_spec(s, ugrid), {"R": R, "shift": shift}


def ic_geo(s, rng, urms):
    al = rng.uniform(0, np.pi / 2); lam0 = rng.uniform(0, 2 * np.pi)
    lats, lons = torch.meshgrid(s.lats, s.lons, indexing="ij"); lo = lons - lam0
    u = torch.cos(lats) * np.cos(al) + torch.cos(lo) * torch.sin(lats) * np.sin(al)
    v = -torch.sin(lo) * np.sin(al)
    ugrid = rescale_rms(s, torch.stack([u, v]), urms)
    return balanced_spec(s, ugrid), {"alpha": al, "lam0": lam0}


def ic_galewsky(s, rng, urms):
    umax = rng.uniform(40.0, 80.0); latc = rng.uniform(np.pi / 6, np.pi / 3) * rng.choice([-1, 1])
    half = np.pi / 2 - np.pi / 7 - np.pi / 4                         # Galewsky half width (phi1 - phi0) / 2
    phi0, phi1 = latc - half, latc + half
    lats, lons = torch.meshgrid(s.lats, s.lons, indexing="ij")
    en = np.exp(-4.0 / (phi1 - phi0) ** 2)
    inside = (lats > phi0) & (lats < phi1)
    u = torch.where(inside, (umax / en) * torch.exp(1.0 / ((lats - phi0) * (lats - phi1)).where(inside, torch.ones_like(lats))),
                    torch.zeros_like(lats))
    lonb = rng.uniform(0, 2 * np.pi); alpha, beta = 1 / 3, 1 / 15
    dl = torch.remainder(lons - lonb + np.pi, 2 * np.pi) - np.pi
    hbump = 120.0 * torch.cos(lats) * torch.exp(-(dl / alpha) ** 2) * torch.exp(-(latc - lats) ** 2 / beta)
    ugrid = torch.stack([u, torch.zeros_like(u)])
    return balanced_spec(s, ugrid, hextra=hbump), {"umax": umax, "latc": latc, "lonb": lonb}


FAMILIES = {"slope": (ic_slope, 12), "rh": (ic_rh, 12), "geo": (ic_geo, 12), "galewsky": (ic_galewsky, None)}


def run(family, split, nruns, seed, urms_lo=6.5, urms_hi=12.0, out_dir="data"):
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    s = make_solver(); ic, spin_h = FAMILIES[family]
    out, meta = [], []; t0 = time.time()
    for r in range(nruns):
        urms = float(rng.uniform(urms_lo, urms_hi))
        uspec, info = ic(s, rng, urms)
        sh = spin_h if spin_h is not None else float(rng.uniform(72, 120))
        uspec = s.timestep(uspec, int(round(sh * STEPS_PER_H)))
        for k in range(NSNAP):
            uspec = s.timestep(uspec, EVERY)
            g = s.spec2grid(uspec); uv = s.getuv(uspec[1:])
            out.append(np.stack([(g[0] / s.gravity).real.numpy(), uv[0].real.numpy(), uv[1].real.numpy()]).astype(np.float64))
        wq = s.quad_weights.reshape(-1, 1).numpy() * np.ones((1, NLON))
        rms_end = float(np.sqrt(((out[-1][1] ** 2 + out[-1][2] ** 2) * wq).sum() / wq.sum()))
        meta.append(dict(info, urms_ic=urms, urms_last=rms_end, spin_h=sh))
        print(f"{family} {split} run {r + 1}/{nruns} {time.time() - t0:.0f}s {meta[-1]}", flush=True)
    X = np.stack(out)
    assert np.isfinite(X).all(), "non finite snapshot"
    np.save(f"{out_dir}/div_{family}_{split}.npy", X)
    import json
    json.dump(meta, open(f"{out_dir}/div_{family}_{split}.json", "w"), indent=1)
    print("saved", X.shape, "h range", X[:, 0].min(), X[:, 0].max(), "max speed", np.sqrt(X[:, 1] ** 2 + X[:, 2] ** 2).max())


if __name__ == "__main__":
    fam, split, nruns, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    lo, hi = (float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 else (6.5, 12.0)
    run(fam, split, nruns, seed, lo, hi)
