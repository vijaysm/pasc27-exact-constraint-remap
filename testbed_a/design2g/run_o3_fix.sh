#!/bin/bash
# Retrains the third order Design 2G seeds 0 and 1 after the 10 nearest candidate fix (seed 2 runs in run_all.sh).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for s in 0 1; do
  python3 design2g.py $s 120 3 > log_o3_s$s.txt 2>&1
done
