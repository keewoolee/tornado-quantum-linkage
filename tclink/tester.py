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


def is_valid(m):
    a = np.abs(m)
    return bool(np.all(a <= 8) and np.all(a >= 1))


class LinkTester:
    def __init__(self, lattice_data):
        self.R2 = lattice_data["R"] ** 2
        self.bases = []
        for b in lattice_data["bases"]:
            self.bases.append((gso(b["rows"]), np.array(b["rows"], dtype=np.int64), b["coeffs"]))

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
