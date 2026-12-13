#!/bin/bash
# Runs Design 2G: orders 2 and 3, seeds 0 1 2, 120 epochs, two at a time.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
printf "%s\n" "0 3" "0 2" "1 3" "1 2" "2 3" "2 2" | xargs -P 2 -L 1 bash -c \
  'python3 design2g.py $0 120 $1 > log_o$1_s$0.txt 2>&1'
