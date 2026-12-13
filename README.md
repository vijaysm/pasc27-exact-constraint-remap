# Conservative remapping with learned components under exact constraints

Code, data and results for the paper

> V. S. Mahadevan and R. L. Jacob, *Conservative Remapping for Coupled Earth System Models: Can Neural Operators
> Learn Under Exact Constraints?* Submitted to the Platform for Advanced Scientific Computing Conference (PASC '27).

The submitted manuscript is in [`paper/main.pdf`](paper/main.pdf). The tag `pasc27-submission` marks the version of
this repository that accompanies it.

## Context

Earth system couplers, such as the one in the Energy Exascale Earth System Model (E3SM), transfer fluxes and states
between component meshes with conservative remapping. A remap must preserve the global integral, reproduce constants
and, for bounded tracers, stay within the range of source values. Neural operators can be evaluated on meshes that
were not seen in training, but nothing in that ability guarantees these properties.

The paper asks whether learned components can work under exact constraints. It tests three designs, each followed
by an exact constraint layer: a learned limiter (Design 1), sparse remap weights predicted from mesh geometry
without computing intersections (Design 2, with the graph network of Design 2G that reproduces polynomials exactly),
and a learned correction in the null space of a source-consistent projection (Design 3). The constraint layers held
their guarantees on every unseen mesh, resolution and flow wherever the constraints were feasible, independently of
training. Within those guarantees, the value of learning differed by design and was compared against classical
remapping at matched cost.

## Layout

| Path | Content | Paper |
|---|---|---|
| `testbed_a/prototype/` | Remap core, Designs 1 and 2 on spherical Voronoi pairs with quadrature overlaps | Sec. 3.3, 3.4, 4.1 |
| `testbed_a/seeds/` | Five replicates of Designs 1 and 2, convergence under refinement, two-way drift and spectra | Sec. 5.1, Table 2 |
| `testbed_a/design2g/` | Design 2G (G2, G3) and the untrained prior G0; trained networks, logs, results | Sec. 3.5, 5.2, Table 3 |
| `zeroshot/` | Designs 1 and 2 applied without retraining to Testbed B meshes, native cells and a masked ocean target | Sec. 4.3, 5.4, Table 7, Fig. 1 |
| `zeroshot/perlmutter/` | Level-3 runs and five-replicate runs on Perlmutter (batches 1 to 3) and their analysis scripts | Sec. 5.4 |
| `testbed_b/experiments/` | Shallow-water testbed, classical maps (FV1, FV2), projections P and P2, Design 3 (SFNO, graph) | Sec. 3.6, 4.2, 5.3, Tables 4, 5 |
| `testbed_b/hpc/` | Polaris (PBS) and Perlmutter (Slurm) job scripts and sweep configurations | Sec. 4.2 |
| `testbed_b/results/` | Stage 0 to 3 GPU results, cost benchmarks and extra evaluations | Sec. 5.3, Tables 5, 6 |
| `checks/` | Scripts that recompute numbers quoted in the paper from the shipped results | |
| `paper/` | Manuscript source and PDF as submitted, and the figure scripts | |
| `provenance/` | Origin and checksum of every file, the cleanup diff, notes on archived outputs | |

Names in the code and the result files are kept as recorded in the original runs:

- `seed` (`s0` to `s4` in file names and tags) is the index of an independent training replicate; the paper calls
  these replicates. A replicate fixes the random initial weights and the order of training samples.
- `oracle` (for example `R2+oracle limiter`) is the Design 1 limiter applied with the reference labels, the bound
  option closest to the exact target average in each flagged cell; the paper calls these the reference labels.
- `his1`, `his2` and `results_his_*` refer to the unstructured Testbed B pair (cubed sphere to icosahedral Voronoi).

## Environment

Python 3.13 with the versions in `requirements.txt` (NumPy 2.5.3, SciPy 1.18.1, PyTorch 2.15.0, torch-harmonics
0.8.0, torch-geometric 2.8.1). Testbed A, Design 2G and the zero-shot tests run on CPUs; Design 3 training used
NVIDIA A100 GPUs on ALCF Polaris. The land mask of the masked target uses `global-land-mask` 1.0.0.

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
```

## Checks from the shipped results (CPU, a few minutes)

```bash
cd checks && ./run_checks.sh
```

This reruns the summary and analysis scripts on the shipped results and compares their output byte for byte with
the archived output, recomputes the Design 2G numbers quoted in `paper/main.tex`, and runs the Testbed B unit
tests. See `provenance/VERIFICATION.md` for the expected output and the two known differences.

## Reproducing the experiments

| Paper item | Command (from the folder named) | Output |
|---|---|---|
| Table 2, Sec. 5.1 (Testbed A) | `testbed_a/seeds`: `python3 seeds_d1.py`, `python3 seeds_d2.py <replicate>`, `python3 conv_seeds.py <replicate>`, then `python3 summarize_d1.py`, `summarize_d2.py`, `summarize_conv.py` | `summary_*.json` |
| Sec. 5.1 (two-way drift, Testbed A) | `testbed_a/seeds`: `python3 roundtrip_spectrum.py` | `results_roundtrip_spectrum.json` |
| Table 3, Sec. 5.2 (Design 2G) | `testbed_a/design2g`: `./run_all.sh` (training, about 25 to 50 min per run), `python3 summarize.py`, `python3 weight_norms.py` | `results_o{2,3}_s*.json`, `summary_design2g.*` |
| Table 4, Sec. 5.3 (P and P2 under refinement) | `testbed_b/experiments`: `python3 refine_study.py` | `results_refine_classical.json` |
| Table 5, Sec. 5.3 (Design 3) | `testbed_b/hpc`: stage 1 to 3 sweeps (see `testbed_b/README.md`), then `python3 experiments/analyze_stage.py results/<stage>` from `testbed_b/` | `results/<stage>/summary.{json,md}` |
| Table 6, Sec. 5.3 (matched cost) | `testbed_b/hpc/bench_cost_polaris.pbs`, then `python3 experiments/matched_ci.py` | `results/bench_cost/`, `results/matched_ci.json` |
| Sec. 5.4, Table 7 (native pairs) | `zeroshot`: `python3 exp_topology.py <pair>` for the four pairs, `python3 summarize_topology.py`; level 1 in `perlmutter/batch1` | `results_topology_*.json` |
| Sec. 5.4 (unstructured Testbed B pair) | `zeroshot`: `python3 eval_pair.py <k> d2`, `python3 summarize_v3.py` | `results_his_L<k>.json`, `summary_v3.json` |
| Sec. 5.4, Fig. 1 (ocean target) | `zeroshot`: `python3 exp_masked.py ...`, `python3 masked_aggproj.py ...`; figure: `paper/make_figures.py ../zeroshot figures` | `results_masked_*.json`, `fig_masked.pdf` |
| Sec. 5.4, Fig. 2 (held-out vortex, ocean target) | figure: `cd paper && python3 make_vortex_compare.py` | `results_masked_globe_L0.json`, `vortex_compare.pdf` |
| Sec. 5.4 (monotonicity) | `zeroshot`: `python3 exp_monotone.py <pair>`; table: `python3 perlmutter/batch2/table_mono.py <dir>` | `results_monotone_*.json` |
| Perlmutter batches | `zeroshot/run_all.sh` (jobs A to D) | `zeroshot/perlmutter/batch*/` |

The Testbed B training and test data are not shipped. `testbed_b/experiments/gen_data.py`, `gen_diverse.py` and
`gen_extra.py` regenerate them; `testbed_b/DATA_SHA256.txt` and `DATA_SHA256_DIV.txt` hold the checksums of the
original data (bitwise identical on CPU).

## Provenance

The code was copied from the working repositories and cleaned of session notes, sandbox paths and personal
references in comments; no computation was changed. `provenance/ORIGINS.tsv` lists the source and sha256 of every
file, `provenance/cleanup.diff` shows every change to the copied files, and `provenance/VERIFICATION.md` records
the checks run after the cleanup. Superseded Design 2G runs are kept in `testbed_a/design2g/superseded/`.

## How to cite

Please cite the paper. Until the proceedings appear, cite the submitted manuscript:

```bibtex
@misc{MahadevanJacob2026remap,
  author       = {Mahadevan, Vijay S. and Jacob, Robert L.},
  title        = {Conservative Remapping for Coupled Earth System Models: Can Neural Operators Learn Under Exact Constraints?},
  year         = {2026},
  note         = {Submitted to the Platform for Advanced Scientific Computing Conference (PASC '27)},
  howpublished = {\url{https://github.com/vijaysm/pasc27-exact-constraint-remap/blob/pasc27-submission/paper/main.pdf}}
}
```

To cite this software and data, use the DOI of the archived release on Zenodo, which also lists a BibTeX entry.
`CITATION.cff` holds the same metadata for the GitHub citation widget.

## License

BSD 3-Clause, see `LICENSE`.

## Acknowledgments

This research was supported as part of the Energy Exascale Earth System Model (E3SM) project, funded by the U.S.
Department of Energy, Office of Science, Office of Biological and Environmental Research. It used resources of the
Argonne Leadership Computing Facility, a U.S. DOE Office of Science user facility at Argonne National Laboratory,
supported under Contract No. DE-AC02-06CH11357.
