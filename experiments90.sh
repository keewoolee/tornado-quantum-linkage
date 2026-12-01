#!/bin/bash
# Detection and false positives against time, up to >= 90% detection.
#
#   ./experiments90.sh all    # tune, then run (which ends with plot); rerun to continue
#   ./experiments90.sh tune   # verify the hash model, build bases, pick checkpoints
#   ./experiments90.sh run    # enumerate pairs at every checkpoint (resumable; rerun to continue)
#   ./experiments90.sh plot   # results/r90/tradeoff.{png,pdf,csv}; works on partial results
#
# A checkpoint is the cheapest (radius, pruning target, #bases) reaching one
# detection goal.
#
# Every stage appends a timestamped copy of its output to results/r90/<stage>.log,
# so it can run unattended:  nohup ./experiments90.sh all > /dev/null 2>&1 &
#
# Knobs (environment): W workers (default: all cores), BASES bases to build,
# GOALS detection goals, NTRUE / NNULL pairs per checkpoint, PY the Python
# command (default: sage -python; PY=python3 works with fpylll, numpy and
# matplotlib installed), NAME output set (default r90). A quick test run that
# leaves the real outputs alone, about 10 minutes on 8 cores:
#   NAME=test BASES=64 GOALS=0.2,0.3 NTRUE=10 NNULL=10 ./experiments90.sh all
set -eo pipefail
cd "$(dirname "$0")"
PY="${PY:-sage -python}"
W=${W:-$($PY -c "import os; print(os.cpu_count())")}
BASES=${BASES:-4096}
GOALS=${GOALS:-"0.3,0.5,0.7,0.8,0.905"}  # 0.905: a little margin above 90%
NTRUE=${NTRUE:-200}
NNULL=${NNULL:-500}
# One BLAS thread per worker process; unbuffered Python so logs are live.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONUNBUFFERED=1
NAME=${NAME:-r90}             # output set: results/$NAME and data/$NAME_*
OUT=results/$NAME
ALL=data/${NAME}_all.pkl       # every basis
CP=data/${NAME}_cp             # checkpoint lattices: data/${NAME}_cp<label>.pkl
CFG=data/${NAME}_checkpoints.json
mkdir -p data $OUT
# Checkpoint labels (e.g. "30 50 70 80 90"), cheapest first.
labels() { $PY -c "import json; print(' '.join(c['label'] for c in json.load(open('$CFG'))))"; }
# Prefix every line with a timestamp.
stamp() { $PY -u -c 'import sys, time
for l in sys.stdin: print(time.strftime("%Y-%m-%d %H:%M:%S"), l, end="", flush=True)'; }

tune() {
  $PY run.py verify-pedersen | tee $OUT/verify_pedersen.txt

  [ -f $ALL ] || $PY run.py prepare --deploy-seed 1 --bases $BASES --R 40 --target 0.01 \
      --workers $W --out $ALL | tee $OUT/prepare.txt | grep -v '^basis '  # per-basis lines: prepare.txt
  $PY run.py tune --lattice $ALL --goals $GOALS --workers $W --out-prefix $CP \
      --curve-out $OUT/curves.csv --config-out $CFG | tee $OUT/tune.txt

  $PY - <<EOF
import json
s = sum(c["nodes"] for c in json.load(open("$CFG"))) * 50e-9  # ~50 ns/node with all workers busy
null_h = $NNULL * s / $W / 3600
true_h = $NTRUE * 0.6 * s / $W / 3600  # rough: true pairs stop at the first hit
print(f"run stage estimate: ~{null_h + true_h:.1f} h with $W workers "
      f"(true pairs ~{true_h:.1f} h, unrelated pairs ~{null_h:.1f} h)")
EOF
}

run() {
  [ -f $CFG ] || { echo "run './experiments90.sh tune' first"; exit 1; }
  # True pairs at every checkpoint first, and check the predictor against real
  # enumeration before spending hours on unrelated pairs.
  for c in $(labels); do
    echo "== true pairs, checkpoint $c"
    $PY run.py pairs --lattice $CP$c.pkl --kind true --count $NTRUE \
        --workers $W --resume --out $OUT/cp${c}_true.jsonl
    chk=$($PY run.py check-predictor --lattice $CP$c.pkl $OUT/cp${c}_true.jsonl | tail -1)
    echo "checkpoint $c: $chk" | tee -a $OUT/check_predictor.txt
  done
  # Unrelated pairs, cheapest checkpoint first, so partial results already plot.
  for c in $(labels); do
    echo "== unrelated pairs, checkpoint $c"
    $PY run.py pairs --lattice $CP$c.pkl --kind null --count $NNULL \
        --workers $W --resume --out $OUT/cp${c}_null.jsonl
  done
  for c in $(labels); do
    echo "== checkpoint $c"
    $PY run.py summary $OUT/cp${c}_true.jsonl $OUT/cp${c}_null.jsonl
  done > $OUT/summary.txt
  plot
}
plot() { $PY run.py plot --config $CFG --curves $OUT/curves.csv --results $OUT --out $OUT/tradeoff; }

case "$1" in
all)
  # Each stage prints to the terminal and keeps its own log; all.log records
  # when they start and end.
  note() { echo "$*" | stamp | tee -a $OUT/all.log; }
  note "== all: tune then run"
  if "$0" tune && "$0" run; then note "== all finished"
  else note "== all FAILED: see $OUT/tune.log and $OUT/run.log"; exit 1; fi
  ;;
tune|run|plot)
  {
    echo "== $1 on $(hostname): NAME=$NAME W=$W BASES=$BASES GOALS=$GOALS NTRUE=$NTRUE NNULL=$NNULL PY='$PY'"
    case "$1" in tune) tune ;; run) run ;; plot) plot ;; esac
    echo "== $1 finished"
  } 2>&1 | stamp | tee -a $OUT/$1.log
  ;;
*)
  sed -n '2,20p' "$0"; exit 1 ;;
esac
