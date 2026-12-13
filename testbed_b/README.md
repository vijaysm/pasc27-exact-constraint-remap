# Testbed B: shallow water with exact supermeshes, and Design 3

Classical maps (FV1, FV2 with a Barth-Jespersen-type limiter), the source-consistent projections P and P2, and the
learned corrections of Design 3 (spherical Fourier neural operator and graph network) on a structured pair (cubed
sphere to latitude-longitude) and an unstructured pair (cubed sphere to icosahedral Voronoi), levels 0 to 3.

| File | Role |
|---|---|
| `experiments/umesh.py`, `ops.py`, `hoproj.py`, `tproj.py`, `analytic.py` | meshes, exact overlaps, FV1/FV2, P and P2, analytic test fields |
| `experiments/gen_data.py`, `gen_diverse.py`, `gen_diverse_all.sh`, `gen_extra.py` | shallow-water data (training, test, out-of-distribution, held-out families) |
| `experiments/learned.py`, `xa_helpers.py`, `eval_lib.py`, `prep_cache.py` | Design 3 models, projection layers in PyTorch, evaluation, caches |
| `experiments/train_gpu.py`, `extra_eval.py`, `cross_arch.py` | training and evaluation of one configuration |
| `experiments/refine_study.py`, `swe_refine.py`, `timing_p2lu.py`, `timing_pass.py` | classical maps and projections under refinement, timings (Table 4) |
| `experiments/bench_cost.py`, `bench_gpu.py`, `cost_value.py`, `matched_ci.py`, `make_cost_table.py` | matched-cost benchmark and its paired bootstrap (Table 6) |
| `experiments/analyze_stage.py`, `paired_stats.py`, `make_s1g_table.py`, `make_s1d_table.py` | seed-pooled gains, bootstrap intervals, acceptance criteria (Table 5) |
| `experiments/test_ops.py`, `test_tproj.py`, `test_umesh.py`, `repro_check.py`, `truthcheck.py` | tests and reproduction checks |
| `hpc/` | job scripts for ALCF Polaris (PBS) and NERSC Perlmutter (Slurm), sweep configurations |
| `results/` | stage 0 to 3 results (`train.json`, `eval.json` per run, `summary.{json,md}` per stage), cost benchmarks |

## Data

The data are not in the repository. Regenerate them on a CPU (bitwise identical to the checksums):

```bash
cd experiments && mkdir -p data
python3 gen_data.py train 36 1 0.8 1.6 && python3 gen_data.py test 8 2 0.8 1.6 && python3 gen_data.py ood 6 3 2.0 2.4
./gen_diverse_all.sh                     # held-out flow families (about 1 hour)
cd data && sha256sum -c ../../DATA_SHA256.txt && sha256sum -c ../../DATA_SHA256_DIV.txt
```

## Runs on Polaris

Set the allocation in the `#PBS -A ACCOUNT_TO_FILL` lines of `hpc/*.pbs` first. From `testbed_b/`:

```bash
source hpc/env_alcf.sh                   # conda module and a virtual environment with torch-harmonics, torch-geometric
hpc/prep_alcf.sh                         # meshes and data caches on CPU
qsub hpc/stage0_polaris.pbs              # stage 0
for k in 0 1 2 3; do qsub -v CFG=hpc/configs_stage1.txt,PART=$k,NPARTS=4 hpc/sweep_polaris.pbs; done   # stage 1, 130 runs
for k in 0 1;     do qsub -v CFG=hpc/configs_stage2.txt,PART=$k,NPARTS=2 hpc/sweep_polaris.pbs; done   # stage 2, 18 runs
P=$(qsub hpc/prep_stage3_polaris.pbs)    # stage 3: rotated runs, training subsets, held-out families
for k in 0 1 2 3; do qsub -W depend=afterok:$P -v CFG=hpc/configs_stage3.txt,PART=$k,NPARTS=4 hpc/sweep_polaris.pbs; done
qsub -W depend=afterok:$P hpc/extra_eval_polaris.pbs
qsub hpc/bench_cost_polaris.pbs          # matched-cost benchmark, about 1 node hour
hpc/collect_results.sh stage1            # copy runs/<tag>/{train,eval}.json into results/stage1
python3 experiments/analyze_stage.py results/stage1
python3 experiments/matched_ci.py
```

New configurations: `python3 hpc/make_configs.py stage1|stage2|stage3`, or add lines of `train_gpu.py` arguments to a
configuration file. `python3 experiments/repro_check.py cpu 0` reproduces the CPU reference results from the shipped
weights (`experiments/*.pt`) once the data exist.
