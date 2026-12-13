#!/bin/bash
# Stage 0 on one A100 (budget: at most about 1 GPU hour). Verifies the GPU code path and measures cost.
#SBATCH -J pasc27-stage0
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -A ACCOUNT_TO_FILL
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus-per-task=1
#SBATCH -t 01:00:00
#SBATCH -o stage0_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/../experiments"
source ../hpc/env_perlmutter.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -W ignore test_tproj.py cuda                                  # projection solvers on GPU agree with LU
python -W ignore repro_check.py cuda 0 1                             # shipped weights on GPU vs round 4 JSON
python -W ignore bench_gpu.py --levels 0 1 2 --widths 0 128 --projs P P2 --steps 10    # cost and memory table
python -W ignore train_gpu.py --kind structured --arch gnn --level 0 --epochs 20 --batch 4 --seed 0 \
       --tag stage0_gnn_structured_L0_s0                             # retrain on GPU, compare 21.0 % (round 4)
