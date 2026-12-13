#!/bin/bash
# Job array: one line of a config file per task, one A100 per task.
#   sbatch --array=1-$(wc -l < configs_stage1.txt)%8 sweep.sbatch configs_stage1.txt
# Each line holds the arguments of train_gpu.py. Tasks resume from their last epoch if requeued.
#SBATCH -J pasc27-sweep
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -A ACCOUNT_TO_FILL
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus-per-task=1
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH -o sweep_%A_%a.log
set -euo pipefail
CFG=$(readlink -f "$1")
ARGS=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$CFG")
cd "$SLURM_SUBMIT_DIR/../experiments"
source ../hpc/env_perlmutter.sh
echo "task $SLURM_ARRAY_TASK_ID: $ARGS"
python -W ignore train_gpu.py $ARGS --resume
