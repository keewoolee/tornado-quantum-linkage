#!/bin/bash
# Reproduces the experimental numbers in README.md in about 9 minutes on an 8-core laptop.
# Without SageMath: PY=python3 ./experiments.sh (needs fpylll and numpy).
set -e
cd "$(dirname "$0")"
PY="${PY:-sage -python}"
W=7
mkdir -p data results

# One deployment (random log P0, log P2). 64 randomized BKZ-60 bases,
# pruned enumeration with radius 40 and pruner target 0.01 per basis.
$PY run.py prepare --deploy-seed 1 --bases 64 --R 40 --target 0.01 --workers $W > results/prepare.log

$PY run.py pairs --lattice data/deploy1.pkl --kind true --count 120 --workers $W --out results/true.jsonl
$PY run.py pairs --lattice data/deploy1.pkl --kind null --count 200 --workers $W --out results/null.jsonl

# Single-core timing (one process, nothing else running)
$PY run.py pairs --lattice data/deploy1.pkl --kind null --count 4 --workers 1 --seed 7 --out results/timing_1core.jsonl

$PY run.py summary --R 40 results/true.jsonl results/null.jsonl | tee results/summary.txt
$PY run.py summary results/timing_1core.jsonl | grep ns/node | tee -a results/summary.txt

# Unpruned enumeration for comparison (single core, about 25 seconds)
$PY run.py fullenum --lattice data/deploy1.pkl | tee results/fullenum.txt
