# Linking Tornado Cash deposits to withdrawals with discrete logs

With discrete logs on BabyJubJub (for example, from a quantum computer), anyone can test whether a deposit and a withdrawal come from the same Tornado Cash note. The test does not pick out a deposit by itself. It raises the chance of guessing the right deposit by a factor of about 6 to 8, at a cost of seconds per pair.

## Why

A note is a nullifier `n` and a secret `s`, each 248 uniform random bits. The deposit publishes `C = Pedersen(n || s)` and the withdrawal publishes `N = Pedersen(n)`. In circomlib's windowed Pedersen hash, everything that depends on `n` cancels:

```
C - N = 2^60 * A * P1 + B * P2
A = sum_{j<38} 32^j m_j,   B = sum_{j<24} 32^j m_{38+j}
m_j in {±1, ..., ±8}: the 62 digits of the secret
```

At most 2^248 of the r ≈ 2^250.6 group elements have this form. So a true pair always has `C - N` of this form, and an unrelated pair has it with probability at most 2^248 / r ≈ 0.165.

## The test

Let λ = log P2 and δ = log C − log N, both to base P1. The pair is consistent if some m with entries in {±1, …, ±8} satisfies Σ w_j m_j ≡ δ (mod r), where w_j = 2^(60+5j) for j < 38 and w_{38+j} = λ · 2^(5j) for j < 24. Ignoring the digit condition, the integer solutions form a coset of a 62-dimensional lattice that depends only on λ.

We list coset points of length at most 40 with pruned enumeration (fplll), repeat this over 64 randomized BKZ-60 bases, and accept if any point has valid digits. The bases are computed once and reused for every pair.

## Results

Simulated logs, one random log P2:

| | passes |
|---|---|
| true pairs (120) | 35.0% ± 4.4% |
| unrelated pairs (200) | 4.5% ± 1.5% |

- The ratio 0.13 ± 0.05 matches the 0.165 bound. A pass makes a pair about 6 to 8 times more likely to be real.
- Cost is at most 64 × 2^22 nodes, about 8 s per pair on one core. Unpruned enumeration to the same radius needs about 2^44.6 nodes.
- Detection tops out near 50% here, because only about half of all secrets have length at most 40.

The discrete logs are simulated. log P0 and log P2 are uniform, and log C and log N follow the circuit layout exactly. A real attack needs one discrete log per deposit, one per withdrawal, and one for the fixed point P2.

## Checking the hash model

`run.py verify-pedersen` takes a few seconds and needs no node install. It checks the model against the hash the pool uses.

`tests/pedersen_vectors.json` holds 20 notes: 4 edge cases and 16 random. Each commitment and nullifier hash was computed twice by `tools/pedersen_vectors.js`, which checks the two agree:

- by circomlib's JS `pedersenHash` at the pinned commit, which is what tornado-cli and the UI use;
- by a witness of tornado-core's `CommitmentHasher` circuit, compiled with circom 0.0.35.

The command then checks:

- the group order and the generators P0, P1, P2 against circomlib;
- that an independent Python port of BabyJubJub and Pedersen (`tclink/babyjub.py`) reproduces every value;
- that the window and segment layout in `tclink/model.py` reproduces every value;
- that `C - N = 2^60 A P1 + B P2` holds on real points, and that the x-coordinate determines the point;
- that `Instance.weights()` gives `log C - log N`.

## Detection against time, up to 90%

Whether pruned enumeration reaches a known secret m can be computed directly: it does exactly when |π_i(m)|² ≤ coeffs[i] · R² at every level i. This matched fplll on every pair tried. So the whole detection-versus-cost curve takes seconds to compute, for any radius, pruning target and number of bases, and only false positives need real enumeration.

`run.py tune` computes these curves. For each detection goal (30, 50, 70, 80 and 90.5% by default) it picks a checkpoint: the cheapest radius, pruning target and number of bases that reach the goal. All bases of a checkpoint share one set of pruning coefficients, so the curves show exactly what the checkpoints run.

```
./setup_cloud.sh          # fresh Linux box: install dependencies, write env.sh; then source env.sh
./experiments90.sh all    # everything below in one go; rerun to resume after an interruption
./experiments90.sh tune   # check the hash model, build bases, choose checkpoints; prints a run-time estimate
./experiments90.sh run    # true and unrelated pairs at every checkpoint, cheapest first; rerun to resume
./experiments90.sh plot   # results/r90/tradeoff.{png,pdf,csv}; also works on partial results
```

The run uses one draw of log P0 and log P2 (the discrete logs are not known; we substitute random values). 4096 bases are built for it, and the checkpoints share them.

The plot shows, against the time to test one pair:

- the predicted best detection at each cost (line) and the measured detection at each checkpoint (dots);
- the expected false-positive rate, 0.152 × predicted detection (dashed), and the measured false positives at each checkpoint (squares).

Each stage appends a timestamped copy of its output to `results/r90/<stage>.log`, so it can run unattended with `nohup`. Settings are read from the environment: `W` (workers, default all cores), `BASES`, `GOALS`, `NTRUE`, `NNULL` and `PY`.

## Reproduce

Needs SageMath, or Python with `fpylll` and `numpy` (run `PY=python3 ./experiments.sh`). `./experiments.sh` takes about 9 minutes on an 8-core laptop and writes `results/`.

Sources: tornado-core `withdraw.circom` (https://github.com/tornadocash/tornado-core/blob/master/circuits/withdraw.circom), circomlib `pedersen.circom` at the pinned commit (https://github.com/tornadocash/circomlib/blob/c372f14d324d57339c88451834bf2824e73bbdbc/circuits/pedersen.circom).

## Technical notes

**The lattice.** Let C be the commitment published at deposit and N the nullifier hash published at withdrawal, and let δ = log C − log N. The pair is consistent if some m ∈ ℤ⁶² with entries in {±1, …, ±8} satisfies Σ w_j m_j ≡ δ (mod r), where the weights w_j are fixed constants of the hash. If we drop the digit condition, the integer vectors m satisfying this equation form a shifted copy of L = {m ∈ ℤ⁶² : Σ w_j m_j ≡ 0 (mod r)}, which is a lattice (https://en.wikipedia.org/wiki/Lattice_(group)). For a linked pair, the secret is one point of this shifted copy. L does not depend on the pair, so we compute once a good basis of L, made of short and nearly orthogonal vectors (lattice reduction, https://en.wikipedia.org/wiki/Lattice_reduction), and reuse it for every pair. A typical secret has length about 40, and about 2^17 points of the shifted copy are shorter. So we list all points of the shifted copy up to some length R and check each one for valid digits. Secrets longer than R are missed, so R trades cost for detection.

**Pruning.** We use R = 40, so about half of all secrets are within reach. Listing everything within this radius takes 2^44.6 steps per pair. Going up to the longest possible secret, of length 8√62 ≈ 63, would catch every linked pair, but takes about 2^69 steps per pair, or hundreds of thousands of years on one core. We use extreme pruning (Gama–Nguyen–Regev 2010, https://doi.org/10.1007/978-3-642-13190-5_13) instead. Each search skips most of the space, so it is cheap (2^22 steps) but often misses the secret. We repeat it on 64 randomized bases of the same lattice. Each basis skips a different part of the space, so the repeated searches together find most secrets within the radius. The total cost is about 8 seconds per pair on one core.

**Software.** Lattice reduction, the choice of pruning, and the search itself all use fplll (https://github.com/fplll/fplll) through its Python interface fpylll (https://github.com/fplll/fpylll). These are standard library calls.
