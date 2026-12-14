"""Why do Designs 2A and 2B lose conservation to about 1e-7 on the finer LL->Vor pair (ll180s-vor7)?

Sec. 5.4 reports relative integral errors of 2A and 2B up to 1e-7 on ll180s-vor7, against roundoff on ll90-vor6.
Both maps end with the affine projection of testbed_a/prototype/design2.py (Cand.project), a minimum-norm
correction computed by LSQR with atol = btol = 1e-15 and at most 20,000 iterations. This script rebuilds the
2A and 2B weights of one replicate exactly as zeroshot/evalcore.py (d2_maps) does, then

  1. repeats the shipped LSQR call and reports why it stopped (istop, iterations, condition estimate);
  2. repeats it with a 10x larger iteration limit;
  3. solves the same minimum-norm problem directly: C_r C_r^T y = b_r - C_r w, w' = w + C_r^T y, where C_r drops
     the one redundant constraint (a_t^T times the row sums equals the sum of the column sums);

and reports the constraint residuals and the relative integral error on Y_2^2 for each. Nothing in the shipped
pipeline is changed. Meshes and candidate graphs need no overlaps, so the script runs on a laptop.

Usage (from the repository root):  python3 checks/diagnose_projection.py [pair ...] [--seed S]
  pair in ll90-vor6 (Omega_0, roundoff in the paper) and ll180s-vor7 (finer pair, 1e-7 in the paper).
Writes checks/diagnose_projection_<pair>_s<S>.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr, splu

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'zeroshot')]
os.environ['D2_CAND'] = 'v3'
from evalcore import (CandV3, MeshView, all_fields, an, latlon_mesh, load_nets, voronoi_mesh)  # noqa: E402

MESHES = {'ll90': lambda: latlon_mesh(90, 180), 'vor6': lambda: voronoi_mesh(6),
          'll180s': lambda: latlon_mesh(180, 360), 'vor7': lambda: voronoi_mesh(7)}


def constraints(c):
    nnz = len(c.r)
    C = sp.vstack([sp.csr_matrix((np.ones(nnz), (c.r, np.arange(nnz))), shape=(c.nt, nnz)),
                   sp.csr_matrix((c.at[c.r], (c.s, np.arange(nnz))), shape=(c.ns, nnz))]).tocsr()
    b = np.concatenate([np.ones(c.nt), c.as_])
    return C, b


def report(c, w, x, yt_mass, label, extra):
    R = c.matrix(w)
    rows = np.abs(np.asarray(R.sum(1)).ravel() - 1).max()
    cols = (np.abs(R.T @ c.at - c.as_) / c.as_).max()
    cons = abs(c.at @ (R @ x) - yt_mass) / abs(yt_mass)
    out = dict(method=label, max_row_sum_error=float(rows), max_rel_col_sum_error=float(cols),
               rel_integral_error_Y22=float(cons), min_weight=float(w.min()), **extra)
    print(f'    {label:28s} rows {rows:.1e}  cols {cols:.1e}  integral {cons:.1e}  ' +
          '  '.join(f'{k} {v}' for k, v in extra.items()), flush=True)
    return out


def run(tag, seed):
    a, b_ = tag.split('-')
    t0 = time.time()
    S, T = MESHES[a](), MESHES[b_]()
    c = CandV3(MeshView(S), MeshView(T))   # as MeshPair.src and .tgt in d2_maps
    print(f'{tag}: {S.n} -> {T.n}, {len(c.r)} candidate edges, {c.n_deficient} deficient target cells '
          f'({c.n_added} edges added), {time.time() - t0:.0f}s', flush=True)
    x = an.unstructured_avg(S, all_fields()['Y22'], refine=2)
    mass = float(c.as_ @ x)
    _, d2 = load_nets()
    nets = d2[seed]
    C, b = constraints(c)
    keep = np.ones(C.shape[0], bool)
    keep[-1] = False                                   # one redundant constraint
    Cr, br = C[keep], b[keep]
    t = time.time()
    M = (Cr @ Cr.T).tocsc()
    lu = splu(M)
    print(f'  direct factorization of C_r C_r^T ({M.shape[0]} rows, {M.nnz} nonzeros): {time.time() - t:.0f}s',
          flush=True)
    res = dict(pair=tag, seed=seed, n_src=S.n, n_tgt=T.n, edges=len(c.r), deficient=c.n_deficient, maps={})
    for name, logits in (('2A', nets['A'].forward(c.F)[:, 0]), ('2B', nets['B'].forward(c.F)[:, 0])):
        w0, err, its = c.sinkhorn(c.seg_softmax(logits))
        print(f'  {name}: Sinkhorn residual {err:.1e} after {its} iterations', flush=True)
        rows = [report(c, w0, x, mass, 'before projection', {})]
        r0 = b - C @ w0
        for lim in (20000, 200000):
            t = time.time()
            out = lsqr(C, r0, atol=1e-15, btol=1e-15, iter_lim=lim)
            rows.append(report(c, w0 + out[0], x, mass, f'LSQR, iter_lim {lim}',
                               dict(istop=int(out[1]), itn=int(out[2]), acond=f'{out[6]:.1e}',
                                    seconds=round(time.time() - t, 1))))
        t = time.time()
        wd = w0 + Cr.T @ lu.solve(br - Cr @ w0)
        rows.append(report(c, wd, x, mass, 'direct (sparse LU)', dict(seconds=round(time.time() - t, 1))))
        res['maps'][name] = rows
    out = Path(__file__).resolve().parent / f'diagnose_projection_{tag}_s{seed}.json'
    out.write_text(json.dumps(res, indent=1))
    print(f'  wrote {out.name}, {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    args = sys.argv[1:]
    seed = 0
    if '--seed' in args:
        i = args.index('--seed'); seed = int(args[i + 1]); del args[i:i + 2]
    for tag in args or ['ll90-vor6', 'll180s-vor7']:
        run(tag, seed)
