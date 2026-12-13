# Stage 0 on Polaris (job 7959746, one node, 4 A100 40 GB), analysed 7 Dec 2026

Environment: torch 2.8.0, CUDA 12.9, torch-harmonics 0.8.0, torch-geometric 2.8.1, numpy 2.2.6, scipy 1.16.2.

1. Projection solvers on the GPU (`test_tproj.py cuda`): lu, chol, cg agree to 3e-13; A y = x to 1.7e-13; gradcheck passes. ALL OK.
2. Shipped round 4 weights evaluated on the GPU (`repro_check.py cuda 0 1`): every test gain reproduces to the printed
   digit (12.1, 21.8, 21.0, 15.6, 56.4, 55.4%). Largest relative differences: 1.1e-3 (SFNO, float32 on GPU vs CPU),
   below 1e-5 for the GNNs. gnn_unstructured_L1 differs by up to 12% in oracle errors only: intended, the level 1
   unstructured truth now uses the 1024 x 2048 grid (commit 03d7f20); its learned gain is unchanged (55.4%).
3. GPU retraining, gnn structured L0, 20 epochs, seed 0 (single seed each; spread unknown until stage 1):

| run | test heat flux gain vs FV2+P [95% CI] | vs FV2+P2 | OOD | TC2 learned / FV2+P2 | RH4 learned / FV2+P2 | train s |
|---|---|---|---|---|---|---|
| round 4 protocol (lat lon, P) | 21.1% [20.4, 21.8] (round 4 CPU: 21.0%) | 20.6% | 19.9% | 1.85 | 1.19 | 42 |
| Cartesian velocity, P | 18.4% [17.8, 19.1] | 18.0% | 17.1% | 1.77 | 1.25 | 37 |
| Cartesian velocity, P2 in the loop | 20.5% [19.7, 21.2] | 20.0% | 19.6% | 1.95 | 1.20 | 47 |

4. Cost (`bench_*.json`, batch 4, no accumulation, seconds per epoch of 288 snapshots):
   L0 1 to 3.3 s; L1 GNN 6 to 11 s, SFNO 1 to 5.4 s; L2 GNN width 64 25 to 34 s (18 to 31 GB), SFNO 3.6 to 28 s.
   GNN width 128 at L2 runs out of memory at batch 4 on a 40 GB A100 (needs gradient accumulation).
5. Problem found: the Cartesian runs spent 16 min of setup and 5 min of evaluation building truth caches inside the GPU
   job (prep had built only the lat lon caches). Fix: `hpc/build_caches.py`, called by `prep_alcf.sh`.

Stage 1 estimate from these numbers (speculative where marked): L0 80 runs x about 5 min = 7 GPU h; L1 40 runs x about
25 min = 17 GPU h (micro batch 1 not benchmarked); L2 10 runs x about 1.3 h = 13 GPU h (evaluation time at L2 not
measured). Total about 37 A100 hours, about 10 Polaris node hours if the four GPUs stay busy.
