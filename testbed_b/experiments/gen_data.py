"""Generate truth snapshots from the torch-harmonics spherical shallow water solver.
Fine grid: equiangular 128 x 256, T85, dt = 150 s. Random balanced initial conditions.
Saves geopotential height h [m], u, v [m/s] on the fine grid.
Usage: python gen_data.py <split> <nruns> <seed> <mach_lo> <mach_hi>
"""
import sys, time, numpy as np, torch
from torch_harmonics.examples import ShallowWaterSolver
torch.set_num_threads(2)
split, nruns, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
mach_lo, mach_hi = float(sys.argv[4]), float(sys.argv[5])
rng = np.random.default_rng(seed); torch.manual_seed(seed)
NLAT, NLON, DT, LMAX = 128, 256, 150.0, 85
SPIN, EVERY, NSNAP = 288, 72, 8           # 12 h spin up, snapshot every 3 h, 8 per run
s = ShallowWaterSolver(NLAT, NLON, DT, lmax=LMAX, mmax=LMAX, grid='equiangular').double()
out = []
t0 = time.time()
for r in range(nruns):
    uspec = s.random_initial_condition(mach=float(rng.uniform(mach_lo, mach_hi)))
    uspec = s.timestep(uspec, SPIN)
    for k in range(NSNAP):
        uspec = s.timestep(uspec, EVERY)
        g = s.spec2grid(uspec)                       # phi, vort, div
        uv = s.getuv(uspec[1:])                      # u, v
        h = (g[0] / s.gravity).real.numpy()
        out.append(np.stack([h, uv[0].real.numpy(), uv[1].real.numpy()]).astype(np.float64))
    print(f"{split} run {r+1}/{nruns} {time.time()-t0:.0f}s", flush=True)
X = np.stack(out)
assert np.isfinite(X).all()
np.save(f"data/{split}.npy", X)
print("saved", X.shape)
