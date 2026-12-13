#!/bin/bash
# Run once on a login node or in an interactive job before the sweeps (CPU work: meshes and data caches).
# Data: copy your train/test/ood.npy into experiments/data/ or regenerate (bitwise identical on CPU, about 15 min):
#   python gen_data.py train 36 1 0.8 1.6 ; python gen_data.py test 8 2 0.8 1.6 ; python gen_data.py ood 6 3 2.0 2.4
#   (cd data && sha256sum -c <(grep npy ../../DATA_SHA256.txt))
set -eo pipefail
cd "$(dirname "$0")/../experiments"
source ../hpc/env_alcf.sh
[ -f data/umesh.pkl ] || python -W ignore test_umesh.py
python -W ignore prep_cache.py
python -W ignore refine_study.py build
python -W ignore ../hpc/build_caches.py --vel latlon cart --levels 0 1 2      # one process per kind, level, velocity
