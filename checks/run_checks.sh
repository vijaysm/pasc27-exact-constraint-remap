#!/bin/bash
# Recompute the summaries and analyses from the shipped results in a temporary copy of the repository and compare
# them byte for byte with the shipped files; recompute the Design 2G numbers quoted in the paper; run the Testbed B
# unit tests. CPU only, a few minutes. Exits non-zero on the first failure.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cp -a "$ROOT"/. "$WORK"/
export PYTHONDONTWRITEBYTECODE=1

echo "== Perlmutter analyses and post-limiting residuals (stdout compared with the archived *_out.txt)"
python3 "$WORK/checks/check_results.py"

echo "== Design 2G numbers in paper/main.tex"
python3 "$WORK/checks/check_design2g.py" "$WORK/testbed_a/design2g" "$WORK/paper/main.tex" | tail -n 1

echo "== Summaries recomputed from the shipped results"
run() { (cd "$WORK/$1" && python3 "$2" > /dev/null); }
run testbed_a/seeds summarize_d1.py
run testbed_a/seeds summarize_d2.py
run testbed_a/seeds summarize_conv.py
run testbed_a/design2g summarize.py
run zeroshot summarize_monotone.py
run zeroshot summarize_topology.py
run zeroshot summarize_v3.py
for st in stage0 stage1 stage2 stage3; do
  (cd "$WORK/testbed_b" && python3 experiments/analyze_stage.py "results/$st" > /dev/null)
done
status=0
for f in testbed_a/seeds/summary_seeds_d1.json testbed_a/seeds/summary_seeds_d2.json testbed_a/seeds/summary_conv.json \
         testbed_a/design2g/summary_design2g.json testbed_a/design2g/summary_design2g.txt \
         zeroshot/summary_monotone.json zeroshot/summary_topology.json zeroshot/summary_v3.json \
         testbed_b/results/stage0/summary.md testbed_b/results/stage1/summary.md \
         testbed_b/results/stage2/summary.md testbed_b/results/stage3/summary.md \
         testbed_b/results/stage0/summary.json testbed_b/results/stage1/summary.json testbed_b/results/stage2/summary.json; do
  if cmp -s "$WORK/$f" "$ROOT/$f"; then echo "identical  $f"; else echo "DIFFERS    $f"; status=1; fi
done
# Bootstrap bounds in this file can differ in the last binary digit between platforms (see provenance/VERIFICATION.md).
python3 - "$WORK/testbed_b/results/stage3/summary.json" "$ROOT/testbed_b/results/stage3/summary.json" <<'EOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
worst = 0.0
def walk(x, y):
    global worst
    if isinstance(x, dict):
        assert x.keys() == y.keys(); [walk(x[k], y[k]) for k in x]
    elif isinstance(x, list):
        assert len(x) == len(y); [walk(u, v) for u, v in zip(x, y)]
    elif isinstance(x, float):
        worst = max(worst, abs(x - y) / max(abs(y), 1e-300))
    else:
        assert x == y
walk(a, b)
print(f"{'within 1e-14' if worst < 1e-14 else 'DIFFERS'}  testbed_b/results/stage3/summary.json (max relative difference {worst:.1e})")
sys.exit(worst >= 1e-14)
EOF

echo "== Testbed B unit tests"
mkdir -p "$WORK/testbed_b/experiments/data"
for t in test_ops.py test_tproj.py test_umesh.py; do
  (cd "$WORK/testbed_b/experiments" && python3 "$t" > /dev/null) && echo "passed     $t"
done
exit $status
