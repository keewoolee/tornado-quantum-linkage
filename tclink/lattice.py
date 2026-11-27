"""The 62-dimensional lattice behind the linkage test.

L = { m in Z^62 : sum_j w_j m_j = 0 (mod r) },  det L = r ~ 2^250.6.
For delta = log C - log N, the pair is consistent iff the coset
{ m : sum_j w_j m_j = delta } contains a vector with every entry in
{+-1, ..., +-8}. L depends only on lam = log P2, so one reduced basis (or one
set of randomized reduced bases) serves every (C, N) pair.
"""
import math
from fpylll import IntegerMatrix, LLL, BKZ, GSO, FPLLL
from fpylll.algorithms.bkz2 import BKZReduction as BKZ2

from .model import R_ORDER as r

n = 62


def build_basis(w):
    """Rows r*e_0 and e_j - (w_j / w_0) e_0 (mod r); w_0 = 2^60 is invertible."""
    inv0 = pow(w[0], -1, r)
    rows = [[r] + [0] * (n - 1)]
    for j in range(1, n):
        row = [0] * n
        row[0] = (-w[j] * inv0) % r
        row[j] = 1
        rows.append(row)
    return IntegerMatrix.from_matrix(rows)


def _bkz(A, block_sizes, max_loops=8):
    for bs in block_sizes:
        par = BKZ.EasyParam(bs, max_loops=max_loops, strategies=BKZ.DEFAULT_STRATEGY,
                            flags=BKZ.AUTO_ABORT | BKZ.MAX_LOOPS | BKZ.GH_BND)
        BKZ2(A)(par)


def base_reduced(w, seed):
    """BKZ-60 reduced basis of L, starting from the plain basis."""
    FPLLL.set_random_seed(seed)
    A = build_basis(w)
    LLL.reduction(A)
    _bkz(A, (20, 30, 40, 50, 60))
    return _rows(A)


def randomized_reduced(rows, seed):
    """Apply a random unimodular transformation to a reduced basis, then
    BKZ-60 reduce again. Different seeds give (nearly) independent bases."""
    FPLLL.set_random_seed(seed)
    B = IntegerMatrix.from_matrix(rows)
    BKZ2(B).randomize_block(0, n, density=n // 2)
    LLL.reduction(B)
    _bkz(B, (20, 40, 60))
    return _rows(B)


def check_basis(w, rows):
    for row in rows:
        assert sum(wj * x for wj, x in zip(w, row)) % r == 0


def _rows(A):
    return [[int(A[i, j]) for j in range(n)] for i in range(n)]


def gso(rows):
    M = GSO.Mat(IntegerMatrix.from_matrix(rows))
    M.update_gso()
    return M


def log2_profile(M):
    return [0.5 * math.log2(M.get_r(i, i)) for i in range(n)]


def gaussian_heuristic():
    lv = (n / 2) * math.log(math.pi) - math.lgamma(n / 2 + 1)
    return math.exp((math.log(r) - lv) / n)


def _rdiv(x, y):
    """round(x / y), exact, any signs."""
    if y < 0:
        x, y = -x, -y
    return (2 * x + y) // (2 * y)


def coset_representative(lam, w, delta):
    """A short y in Z^62 (entries in [-16, 15]) with sum w_j y_j = delta.

    Write delta = 2^60 A + lam B (mod r) with |A| ~ 2^160, |B| ~ 2^90 by
    reducing the 2D lattice {(A, B) : A + lam' B = 0 (mod r)} (lam' =
    lam / 2^60) and rounding. Then expand A and B in balanced base 32."""
    inv60 = pow(2, -60, r)
    lam2 = lam * inv60 % r
    d2 = delta * inv60 % r
    S2 = 2 ** 140  # weight B by 2^70
    ip = lambda a, b: a[0] * b[0] + S2 * a[1] * b[1]
    a, b = (r, 0), ((-lam2) % r, 1)
    if ip(a, a) > ip(b, b):
        a, b = b, a
    while True:  # Lagrange reduction
        q = _rdiv(ip(a, b), ip(a, a))
        b = (b[0] - q * a[0], b[1] - q * a[1])
        if ip(b, b) >= ip(a, a):
            break
        a, b = b, a
    det = a[0] * b[1] - a[1] * b[0]
    c1 = _rdiv(d2 * b[1], det)
    c2 = _rdiv(-a[1] * d2, det)
    A_ = d2 - c1 * a[0] - c2 * b[0]
    B_ = -c1 * a[1] - c2 * b[1]
    assert (A_ + lam2 * B_ - d2) % r == 0

    def digits(x, k):
        out = []
        for _ in range(k):
            d = x % 32
            if d >= 16:
                d -= 32
            out.append(d)
            x = (x - d) // 32
        assert x == 0
        return out

    y = digits(A_, 38) + digits(B_, 24)
    assert sum(wj * yj for wj, yj in zip(w, y)) % r == delta % r
    return y
