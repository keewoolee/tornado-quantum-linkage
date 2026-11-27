# Linking Tornado Cash deposits to withdrawals with discrete logs

With discrete logs on BabyJubJub (for example, from a quantum computer), anyone can test whether a deposit and a withdrawal come from the same Tornado Cash note. The test does not pick out a deposit by itself. It shrinks every anonymity set by a factor of about 6 to 8, at a cost of seconds per pair.

## Why

A note is a nullifier `n` and a secret `s`, each 248 uniform random bits. The deposit publishes `C = Pedersen(n || s)` and the withdrawal publishes `N = Pedersen(n)`. In circomlib's windowed Pedersen hash, everything that depends on `n` cancels:

```
C - N = 2^60 * A * P1 + B * P2
A = sum_{j<38} 32^j m_j,   B = sum_{j<24} 32^j m_{38+j}
m_j in {±1, ..., ±8}: the 62 digits of the secret
```

Only 2^248 of the r ≈ 2^250.6 group elements have this form. So a true pair always has `C - N` of this form, and an unrelated pair has it with probability at most 2^248 / r ≈ 0.165.

## The test

Let `lam = log P2` and `delta = log C - log N`, both to base `P1`. The pair is consistent if some `m` with entries in {±1, ..., ±8} solves `sum_j w_j m_j = delta (mod r)`, where `w_j = 2^(60+5j)` for `j < 38` and `w_{38+j} = lam * 2^(5j)`. The solutions form a coset of a 62-dimensional lattice that depends only on `lam`.

We list coset points of length at most 40 with pruned enumeration (fplll), repeat this over 64 randomized BKZ-60 bases, and accept if any point has valid digits. The bases are computed once per deployment.

## Results

Simulated logs, one deployment:

| | passes |
|---|---|
| true pairs (120) | 35.0% ± 4.4% |
| unrelated pairs (200) | 4.5% ± 1.5% |

- The ratio 0.13 ± 0.05 matches the 0.165 bound. A pass makes a pair about 6 to 8 times more likely to be real.
- Cost is at most 64 × 2^22 nodes, about 8 s per pair on one core. Unpruned enumeration to the same radius needs about 2^44.6 nodes.
- Detection tops out near 50% here, because only about half of all secrets have length at most 40.

The discrete logs are simulated. `log P0` and `log P2` are uniform, and `log C` and `log N` follow the circuit layout exactly. A real attack needs one discrete log per deposit and one per withdrawal.

## Reproduce

Needs SageMath, or Python with `fpylll` and `numpy`. `./experiments.sh` takes about 9 minutes on an 8-core laptop and writes `results/`.

Sources: tornado-core `withdraw.circom` (https://github.com/tornadocash/tornado-core/blob/master/circuits/withdraw.circom), circomlib `pedersen.circom` at the pinned commit (https://github.com/tornadocash/circomlib/blob/c372f14d324d57339c88451834bf2824e73bbdbc/circuits/pedersen.circom).
