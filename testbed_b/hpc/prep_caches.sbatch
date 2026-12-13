#!/bin/bash
# CPU job: builds the level 1 to 2 meshes and the per level data caches once, before the GPU sweep,
# so that GPU jobs do not spend their time on numpy preprocessing.
#SBATCH -J pasc27-prep
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -A ACCOUNT_TO_FILL
#SBATCH -N 1
#SBATCH -t 03:00:00
#SBATCH -o prep_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/../experiments"
source ../hpc/env_perlmutter.sh
python -W ignore prep_cache.py
python -W ignore refine_study.py build                              # unstructured meshes L1..L3 + exact overlaps
python -W ignore -c "
from learned import Setup
for lev in [0, 1, 2]:
    for kind in ['structured', 'unstructured']:
        s = Setup(kind, 'gnn', lev)
        for sp in ['train', 'test', 'ood']:
            s.swe(sp); print(kind, lev, sp, 'cached', flush=True)
"
