#!/bin/bash
# Detection and false positives against time, up to >= 90% detection.
#
#   ./experiments90.sh tune   # verify the hash model, build bases, pick checkpoints
#   ./experiments90.sh run    # enumerate pairs at every checkpoint (resumable; rerun to continue)
#   ./experiments90.sh plot   # results/r90/tradeoff.{png,pdf,csv}; works on partial results
#
# A checkpoint is the cheapest (radius, pruning target, #bases) reaching one
# detection goal.
#
# Knobs (environment): W workers, BASES bases to build, GOALS detection goals,
# NTRUE / NNULL pairs per checkpoint, PY the Python command.
set -eo pipefail
cd "$(dirname "$0")"
PY="${PY:-sage -python}"
W=${W:-7}
BASES=${BASES:-4096}
GOALS=${GOALS:-"0.3,0.5,0.7,0.8,0.905"}  # 0.905: a little margin above 90%
NTRUE=${NTRUE:-200}
NNULL=${NNULL:-500}
# One BLAS thread per worker process.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=results/r90
ALL=data/r90_all.pkl          # every basis
CP=data/r90_cp                # checkpoint lattices: data/r90_cp<label>.pkl
CFG=data/r90_checkpoints.json
mkdir -p data $OUT
# Checkpoint labels (e.g. "30 50 70 80 90"), cheapest first.
labels() { $PY -c "import json; print(' '.join(c['label'] for c in json.load(open('$CFG'))))"; }

case "$1" in
tune)
  $PY run.py verify-pedersen | tee $OUT/verify_pedersen.txt

  [ -f $ALL ] || $PY run.py prepare --deploy-seed 1 --bases $BASES --R 40 --target 0.01 \
      --workers $W --out $ALL > $OUT/prepare.log
  $PY run.py tune --lattice $ALL --goals $GOALS --workers $W --out-prefix $CP \
      --curve-out $OUT/curves.csv --config-out $CFG | tee $OUT/tune.txt

  $PY - <<EOF
import json
s = sum(c["nodes"] for c in json.load(open("$CFG"))) * 50e-9  # ~50 ns/node with all workers busy
null_h = $NNULL * s / $W / 3600
true_h = $NTRUE * 0.6 * s / $W / 3600  # rough: true pairs stop at the first hit
print(f"\nrun stage estimate: ~{null_h + true_h:.1f} h with $W workers "
      f"(true pairs ~{true_h:.1f} h, unrelated pairs ~{null_h:.1f} h)")
EOF
  ;;
run)
  [ -f $CFG ] || { echo "run './experiments90.sh tune' first"; exit 1; }
  # True pairs at every checkpoint first, and check the predictor against real
  # enumeration before spending hours on unrelated pairs.
  for c in $(labels); do
    $PY run.py pairs --lattice $CP$c.pkl --kind true --count $NTRUE \
        --workers $W --resume --out $OUT/cp${c}_true.jsonl
    chk=$($PY run.py check-predictor --lattice $CP$c.pkl $OUT/cp${c}_true.jsonl | tail -1)
    echo "checkpoint $c: $chk" | tee -a $OUT/check_predictor.txt
  done
  # Unrelated pairs, cheapest checkpoint first, so partial results already plot.
  for c in $(labels); do
    $PY run.py pairs --lattice $CP$c.pkl --kind null --count $NNULL \
        --workers $W --resume --out $OUT/cp${c}_null.jsonl
  done
  for c in $(labels); do
    echo "== checkpoint $c"
    $PY run.py summary $OUT/cp${c}_true.jsonl $OUT/cp${c}_null.jsonl
  done > $OUT/summary.txt
  $PY run.py plot
  ;;
plot)
  $PY run.py plot
  ;;
*)
  sed -n '2,12p' "$0"; exit 1 ;;
esac
