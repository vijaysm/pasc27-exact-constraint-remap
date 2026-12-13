#!/bin/bash
# Copy the small outputs of a stage into results/<stage>/ so they can be committed (weights stay on the file system).
#   hpc/collect_results.sh stage0     PBS logs, bench_*.json, repro_check_cuda.json, stage0_retrain*.log, runs/stage0_*
#   hpc/collect_results.sh stage1     PBS logs of the sweep, runs/s1_*  (and logs/s1_*.log)
#   hpc/collect_results.sh stage2     runs/s2_*
#   hpc/collect_results.sh stage3     runs/s3_*  (extra_eval.py and bench_cost.py write to results/ directly)
# Then: git add results && git commit -m "<stage> results" && git push
set -eo pipefail
cd "$(dirname "$0")/.."
ST=${1:?usage: collect_results.sh stage0|stage1|stage2}
case $ST in stage0) PRE=stage0_ ;; stage1) PRE=s1_ ;; stage2) PRE=s2_ ;; stage3) PRE=s3_ ;; *) PRE=${ST}_ ;; esac
OUT=results/$ST; mkdir -p "$OUT/runs" "$OUT/pbs"
shopt -s nullglob
case $ST in stage0) JOBS="pasc27-stage0 pasc27-prep" ;; *) JOBS="pasc27-sweep" ;; esac
for j in $JOBS; do
  find . -path ./experiments/data -prune -o -path ./results -prune -o \( -name "$j.o*" -o -name "$j.e*" \) -type f -print |
    while read -r f; do cp -p "$f" "$OUT/pbs/"; done
done
if [ "$ST" = stage0 ]; then
  for f in experiments/bench_*.json experiments/repro_check_cuda.json experiments/stage0_retrain*.log; do [ -f "$f" ] && cp -p "$f" "$OUT/"; done
fi
n=0
for d in experiments/runs/${PRE}*/; do
  t=$(basename "$d"); mkdir -p "$OUT/runs/$t"
  for f in train.json eval.json; do [ -f "$d/$f" ] && cp -p "$d/$f" "$OUT/runs/$t/"; done
  [ -f "experiments/logs/$t.log" ] && cp -p "experiments/logs/$t.log" "$OUT/runs/$t/"
  n=$((n+1))
done
echo "collected $n runs and $(ls "$OUT/pbs" | wc -l) PBS logs into $(pwd)/$OUT"; du -sh "$OUT"; ls "$OUT"
if [ "$n" -eq 0 ]; then
  echo "WARNING: no experiments/runs/${PRE}* directories found. Check: qstat -xu \$USER; ls experiments/runs; ls experiments/logs" >&2
  exit 1
fi
