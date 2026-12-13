# Changes to the Design 2G code during the runs

- `superseded/smoke_v1_design2g.py`: first version, with an iterative least-squares global projection.
- `design2g.py`: the global projection was changed from an LU factorization of the normal equations to block
  elimination of the reproduction rows plus a Schur complement on the conservation rows, after the normal-equations
  LU stalled at the finest level. Both give the same minimum-norm solution (checked to 1e-14). The third-order
  candidates were widened with the ten nearest sources after one unseen pair had three targets with only five
  candidates, which made their rows infeasible. An evaluation-only mode was added.
- `results_o2_s0.json` was produced with the earlier solver. All third-order results were produced after both changes.
- Files with the suffix `_prefix_kmin` in `superseded/` are third-order runs before the candidate change.
