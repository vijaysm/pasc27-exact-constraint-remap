#!/bin/bash
# Diversified families (gen_diverse.py): 24 training runs (192 snapshots) and 6 test runs (48) per family.
# Skips outputs that already exist. About 1 hour on 2 CPU cores (galewsky dominates: 3 to 5 day spin up).
set -e
cd "$(dirname "$0")"
i=0
for fam in slope rh geo galewsky; do
  i=$((i+1))
  [ -f data/div_${fam}_train.npy ] || python -W ignore gen_diverse.py $fam train 24 $((10+i)) > data/gen_div_${fam}_train.log 2>&1
  [ -f data/div_${fam}_test.npy ] || python -W ignore gen_diverse.py $fam test 6 $((20+i)) > data/gen_div_${fam}_test.log 2>&1
done
(cd data && sha256sum div_*.npy)
