"""The linkage test: pruned CVP enumeration over several reduced bases.

For a pair with log C - log N = delta, take a short coset representative y and
enumerate lattice vectors v with |y - v| <= R, pruned. Every candidate
m = y - v is checked for entries in {+-1, ..., +-8}. A pruned run misses some
solutions, so the test repeats over independently randomized bases of the same
lattice (extreme pruning). The bases and pruning coefficients are computed once
per deployment and reused for every pair.
"""
import time
import numpy as np
from fpylll import Pruning, Enumeration, EvaluatorStrategy
from fpylll.fplll.enumeration import EnumerationError

from .lattice import gso, n


def pruning_for(rows, R, target, preproc_cost=2.0 ** 30):
    M = gso(rows)
    gso_r = [M.get_r(i, i) for i in range(n)]
    pr = Pruning.run(R * R, preproc_cost, gso_r, target, flags=Pruning.GRADIENT | Pruning.CVP)
    cost = Pruning.Pruner(R * R, preproc_cost, [gso_r], target,
                          flags=Pruning.CVP).single_enum_cost(pr.coefficients)
    return list(pr.coefficients), float(pr.expectation), float(cost)


def enum_cost(rows, R, coeffs, preproc_cost=2.0 ** 30):
    """Pruner's node estimate for one pruned enumeration with these coefficients."""
    M = gso(rows)
    gso_r = [M.get_r(i, i) for i in range(n)]
    return float(Pruning.Pruner(R * R, preproc_cost, [gso_r], 0.5,
                                flags=Pruning.CVP).single_enum_cost(list(coeffs)))


def gs_frame(rows):
    """Orthonormal Q with b_i in span(q_0, ..., q_i), from the QR factorization of B^T."""
    Q, _ = np.linalg.qr(np.array(rows, dtype=np.float64).T)
    return Q


def projected_tails(Q, M):
    """T[s, i] = |pi_i(m_s)|^2, the squared length of m_s orthogonal to b_0..b_{i-1}."""
    Z = np.atleast_2d(M) @ Q
    return np.cumsum((Z * Z)[:, ::-1], axis=1)[:, ::-1]


def planted_found(T, coeffs, R2):
    """Whether pruned enumeration of the coset y + L reaches the point m.

    Enumeration around y visits the lattice point v = y - m iff every partial
    distance stays in bounds: |pi_i(m)|^2 <= coeffs[i] * R^2 for all i (fplll's
    convention, coeffs[0] = 1). So detection of a known secret needs no
    enumeration. check-predictor compares this against real runs."""
    return np.all(T <= np.asarray(coeffs) * R2 * (1 + 1e-9), axis=-1)


def random_secrets(rng, count, dim=n):
    """Secret digits of uniform random notes: magnitude 1..8 and sign, uniform."""
    return rng.integers(1, 9, (count, dim)) * rng.choice(np.array([-1, 1]), (count, dim))


def is_valid(m):
    a = np.abs(m)
    return bool(np.all(a <= 8) and np.all(a >= 1))


class LinkTester:
    def __init__(self, lattice_data):
        self.R2 = lattice_data["R"] ** 2
        self.bases = []
        self.frames = []
        for b in lattice_data["bases"]:
            self.bases.append((gso(b["rows"]), np.array(b["rows"], dtype=np.int64), b["coeffs"]))
            self.frames.append(gs_frame(b["rows"]))

    def predict_first_planted(self, m, max_bases=None):
        """Index of the first basis whose pruned enumeration reaches m, or None."""
        for i, (Q, (_, _, coeffs)) in enumerate(zip(self.frames[:max_bases], self.bases)):
            if planted_found(projected_tails(Q, m), coeffs, self.R2)[0]:
                return i
        return None

    def test(self, y, planted=None, max_bases=None, stop_at_first=True):
        """Run bases in order. Returns the index of the first basis that finds a
        valid vector (None if none does) plus per-basis nodes and times."""
        yv = np.array(y, dtype=np.int64)
        res = {"first_valid": None, "first_planted": None, "other_valid": 0,
               "nodes": [], "seconds": []}
        for i, (M, B, coeffs) in enumerate(self.bases[:max_bases]):
            hit = {"valid": False, "planted": False}

            def cb(x):
                c = np.rint(np.asarray(x, dtype=np.float64)).astype(np.int64)
                m = yv - c @ B
                if is_valid(m):
                    hit["valid"] = True
                    if planted is not None and np.array_equal(m, planted):
                        hit["planted"] = True
                    else:
                        res["other_valid"] += 1
                return False  # never shrink the radius

            E = Enumeration(M, nr_solutions=1, strategy=EvaluatorStrategy.BEST_N_SOLUTIONS,
                            callbackf=cb)
            t0 = time.perf_counter()
            try:
                E.enumerate(0, n, self.R2, 0, target=M.from_canonical(tuple(int(v) for v in y)),
                            pruning=coeffs)
            except EnumerationError:
                pass
            res["seconds"].append(time.perf_counter() - t0)
            res["nodes"].append(int(sum(E.get_nodes(level=k) for k in range(n))))
            if hit["valid"] and res["first_valid"] is None:
                res["first_valid"] = i
            if hit["planted"] and res["first_planted"] is None:
                res["first_planted"] = i
            if stop_at_first and res["first_valid"] is not None:
                break
        return res
