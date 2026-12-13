#!/bin/bash
# Runs jobs A to D of README.md on one Perlmutter CPU node. Run from this directory, inside the venv.
# Each job is one Python process; jobs run in parallel and log to logs/.
set -u
cd "$(dirname "$0")"
mkdir -p logs
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export D2_CAND=v3

# Step 0: build the level 3 Testbed B pair once (shared cache, avoids two jobs writing it at once)
python3 -c "from common_v3 import build_pair; build_pair(3); print('done')" > logs/build_L3.log 2>&1

# Job A: Design 2 on the unstructured Testbed B pair at level 3, one process per seed
for s in 0 1 2 3 4; do
  D2_SEEDS=$s OUT_TAG=_s$s python3 eval_pair.py 3 d2 > logs/A_his_L3_d2_s$s.log 2>&1 &
done

# Job B: ocean target culled by global-land-mask 1.0.0 at level 3, then the merged constraints
( MASK=globe python3 exp_masked.py 3 > logs/B_masked_globe_L3.log 2>&1
  MASK=globe python3 "$PWD/masked_aggproj.py" 3 > logs/B_masked_agg_globe_L3.log 2>&1 ) &

# Job C: the four cell type pairs, every mesh refined once, then plain and merged projections
for p in cs128-ll360 cs128-vor7 ll180s-cs128 ll180s-vor7; do
  ( python3 exp_topology.py $p > logs/C_topo_$p.log 2>&1
    NOGRAM=1 python3 topo_aggproj.py $p > logs/C_topo_agg_$p.log 2>&1 ) &
done
# Job D: monotonicity on rough fields (cap, Y16_32, land indicator) on the unstructured Testbed B pair at level 2, all five seeds
for s in 0 1 2 3 4; do
  D2_SEEDS=$s OUT_SUFFIX=_s$s python3 exp_monotone.py his2 > logs/D_mono_his2_s$s.log 2>&1 &
done
wait
echo "all jobs finished"; grep -L "^done" logs/*.log || true
