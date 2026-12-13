"""Extra data sets for the stage 3 experiments (same format as gen_data.py: (N, 3, 128, 256) h [m], u, v [m/s],
equiangular 128 x 256 grid with poles, 8 snapshots per run).

  slope <p> <nruns> <seed>    held out balanced flows with a FIXED energy spectrum slope E(l) ~ l^-p (the slope family
                              of gen_diverse.py draws p ~ U(1, 5)); writes data/sweep_p<p>_test.npy. The roughness sweep
                              evaluates trained models on p = 1 ... 8 to test the conditional mean explanation of the
                              TC2 loss (gain should fall as the flow gets smoother than the training data).
  rotate <split> <seed>       every run of data/<split>.npy rotated on the sphere by its own uniformly random rotation
                              (same rotation for the 8 snapshots of a run); writes data/rot_<split>.npy. Each snapshot is
                              synthesized at T85 on a 512 x 1024 equiangular grid, h and the Cartesian velocity are
                              sampled at the rotated points (bilinear, error O(h^2) on the 4x finer grid), the velocity is
                              rotated, and the result is truncated back to T85 on the 128 x 256 grid. Used to test whether
                              the TC2 loss comes from grid orientation (augmentation by rotation).
  subset <split> <frac>       the first round(frac * runs) runs of data/<split>.npy (whole runs, 8 snapshots each);
                              writes data/<split>_f<100 frac>.npy for the learning curve.
Usage (from experiments/): python gen_extra.py slope 3 4 101 ; python gen_extra.py rotate train 7 ;
                           python gen_extra.py subset train 0.25
"""
import sys, json, numpy as np, torch
import torch_harmonics as th
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.transform import Rotation

NLAT, NLON, LMAX, NSNAP = 128, 256, 86, 8


def slope(p, nruns, seed):
    import gen_diverse as gd

    def ic(s, rng, urms):
        l = s.l[:, :1].reshape(-1)
        amp = torch.zeros_like(l); amp[1:] = (l[1:] * (l[1:] + 1)) ** 0.5 * l[1:] ** (-p / 2)
        coef = torch.tensor(rng.normal(size=(s.lmax, s.mmax)) + 1j * rng.normal(size=(s.lmax, s.mmax)), dtype=torch.complex128)
        coef[:, 0] = coef[:, 0].real
        vspec = torch.tril(coef * amp[:, None] / np.sqrt(2 * l.clamp_min(1)[:, None] + 1))
        vd = torch.zeros(2, s.lmax, s.mmax, dtype=torch.complex128); vd[0] = vspec
        return gd.balanced_spec(s, gd.rescale_rms(s, s.getuv(vd), urms)), {"p": p}
    name = f"sweep_p{p:g}"
    gd.FAMILIES[name] = (ic, 12)
    gd.run(name, "test", nruns, seed)                     # writes data/div_sweep_p<p>_test.npy
    import os
    os.replace(f"data/div_{name}_test.npy", f"data/{name}_test.npy"); os.replace(f"data/div_{name}_test.json", f"data/{name}_test.json")
    print("wrote", f"data/{name}_test.npy")


def rotate(split, seed):
    D = np.load(f"data/{split}.npy"); assert D.shape[1:] == (3, NLAT, NLON) and len(D) % NSNAP == 0, D.shape
    NF = 4 * NLAT
    from torch_harmonics.examples import ShallowWaterSolver
    # velocity through the vector transform (vorticity and divergence), as the solver does: the scalar transform of
    # the u, v components is not smooth at the poles and leaves O(0.1 m/s) errors there
    sv = lambda n: ShallowWaterSolver(n, 2 * n, 150.0, lmax=LMAX, mmax=LMAX, grid="equiangular").double()
    S, SF = sv(NLAT), sv(NF)
    sht, up, isht = S.grid2spec, SF.spec2grid, S.spec2grid
    lat = lambda n: np.pi / 2 - np.pi * np.arange(n) / (n - 1)             # torch-harmonics equiangular nodes (poles included)
    lon = lambda n: 2 * np.pi * np.arange(n) / n
    la_f, lo_f = lat(NF)[::-1].copy(), np.append(lon(2 * NF), 2 * np.pi)   # ascending, periodic copy of lon 0
    LA, LO = np.meshgrid(lat(NLAT), lon(NLON), indexing="ij")
    P = np.stack([np.cos(LA) * np.cos(LO), np.cos(LA) * np.sin(LO), np.sin(LA)], -1).reshape(-1, 3)
    e_lon = np.stack([-np.sin(LO), np.cos(LO), 0 * LO], -1).reshape(-1, 3)
    e_lat = np.stack([-np.sin(LA) * np.cos(LO), -np.sin(LA) * np.sin(LO), np.cos(LA)], -1).reshape(-1, 3)
    LAf, LOf = np.meshgrid(lat(NF), lon(2 * NF), indexing="ij")
    rng = np.random.default_rng(seed); out, meta = [], []
    for r in range(len(D) // NSNAP):
        R = Rotation.random(random_state=rng); Rm = R.as_matrix()
        Q = P @ Rm                                                          # q = R^T p for every output point p
        qla, qlo = np.arcsin(np.clip(Q[:, 2], -1, 1)), np.mod(np.arctan2(Q[:, 1], Q[:, 0]), 2 * np.pi)
        qo = qlo
        for d in D[r * NSNAP:(r + 1) * NSNAP]:
            d = torch.tensor(d)
            f = np.concatenate([up(sht(d[0]))[None].real.numpy(), SF.getuv(S.vrtdivspec(d[1:])).real.numpy()])   # h, u, v, fine grid
            V = np.stack([-f[1] * np.sin(LOf) - f[2] * np.sin(LAf) * np.cos(LOf),
                          f[1] * np.cos(LOf) - f[2] * np.sin(LAf) * np.sin(LOf), f[2] * np.cos(LAf)])
            vals = []
            for g in [f[0], *V]:
                g = np.concatenate([g, g[:, :1]], 1)[::-1]                  # periodic lon, ascending lat
                vals.append(RegularGridInterpolator((la_f, lo_f), g)(np.stack([qla, qo], -1)))
            h, Vq = vals[0], np.stack(vals[1:], -1) @ Rm.T                   # rotate the vectors: V'(p) = R V(R^T p)
            u, v = (Vq * e_lon).sum(-1), (Vq * e_lat).sum(-1)
            g3 = torch.tensor(np.stack([h, u, v]).reshape(3, NLAT, NLON))
            out.append(np.concatenate([isht(sht(g3[0]))[None].real.numpy(), S.getuv(S.vrtdivspec(g3[1:])).real.numpy()]))  # T85
        meta.append({"run": r, "rotvec": R.as_rotvec().tolist()}); print(f"rotated run {r + 1}/{len(D) // NSNAP}", flush=True)
    X = np.stack(out); assert np.isfinite(X).all()
    np.save(f"data/rot_{split}.npy", X); json.dump(meta, open(f"data/rot_{split}.json", "w"), indent=1)
    print("wrote", f"data/rot_{split}.npy", X.shape, "h range", X[:, 0].min(), X[:, 0].max())


def subset(split, frac):
    D = np.load(f"data/{split}.npy"); nr = len(D) // NSNAP; k = max(1, int(round(frac * nr)))
    name = f"data/{split}_f{int(round(100 * frac))}.npy"
    np.save(name, D[:k * NSNAP]); print("wrote", name, f"{k}/{nr} runs")


if __name__ == "__main__":
    torch.set_num_threads(4)
    c = sys.argv[1]
    if c == "slope":
        slope(float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    elif c == "rotate":
        rotate(sys.argv[2], int(sys.argv[3]))
    elif c == "subset":
        subset(sys.argv[2], float(sys.argv[3]))
    else:
        sys.exit(__doc__)
