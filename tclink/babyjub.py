"""BabyJubJub and circomlib's Pedersen hash, on real curve points.

Used only to check that tclink.model describes the hash Tornado Cash uses.
Ported from circomlib at the commit tornado-core pins
(c372f14d324d57339c88451834bf2824e73bbdbc): src/babyjub.js and
circuits/pedersen.circom. Reference values from the JS code and the circuit
itself are in tests/pedersen_vectors.json (made by tools/pedersen_vectors.js).
"""
P = 21888242871839275222246405745257275088548364400416034343698204186575808495617  # BN254 scalar field
A = 168700
D = 168696
SUBORDER = 2736030358979909402780800718157159386076813972158567259200215660948447373041
ZERO = (0, 1)

# pedersen.circom, BASE[0..2] (segments 0, 1, 2; Tornado uses at most 3).
BASE = [
    (10457101036533406547632367118273992217979173478358440826365724437999023779287,
     19824078218392094440610104313265183977899662750282163392862422243483260492317),
    (2671756056509184035029146175565761955751135805354291559563293617232983272177,
     2663205510731142763556352975002641716101654201788071096152948830924149045094),
    (5802099305472655231388284418920769829666717045250560929368476121199858275951,
     5980429700218124965372158798884772646841287887664001482443826541541529227896),
]


def add(p, q):
    x1, y1 = p
    x2, y2 = q
    t = D * x1 * x2 * y1 * y2 % P
    x = (x1 * y2 + y1 * x2) * pow(1 + t, -1, P) % P
    y = (y1 * y2 - A * x1 * x2) * pow(1 - t, -1, P) % P
    return (x, y)


def neg(p):
    return ((-p[0]) % P, p[1])


def mul(p, k):
    """k * p for any integer k (negative k allowed)."""
    if k < 0:
        return mul(neg(p), -k)
    acc = ZERO
    while k:
        if k & 1:
            acc = add(acc, p)
        p = add(p, p)
        k >>= 1
    return acc


def on_curve(p):
    x2, y2 = p[0] * p[0] % P, p[1] * p[1] % P
    return (A * x2 + y2 - 1 - D * x2 * y2) % P == 0


def in_subgroup(p):
    return on_curve(p) and mul(p, SUBORDER) == ZERO


def pedersen_hash(bits):
    """circomlib Pedersen(n) on a list of bits: 200-bit segments, each with
    base BASE[segment], split into 4-bit windows. Window w of a segment adds
    (1 + b0 + 2 b1 + 4 b2) * (1 - 2 b3) * 32^w * BASE[segment].
    Written from the circuit, independently of tclink.model."""
    acc = ZERO
    for seg in range(0, len(bits), 200):
        chunk = bits[seg:seg + 200]
        chunk = chunk + [0] * (-len(chunk) % 4)
        scalar = 0
        for w in range(len(chunk) // 4):
            b0, b1, b2, b3 = chunk[4 * w:4 * w + 4]
            scalar += (1 + b0 + 2 * b1 + 4 * b2) * (1 - 2 * b3) * 32 ** w
        acc = add(acc, mul(BASE[seg // 200], scalar))
    return acc


def bits_le(x, n):
    return [(x >> i) & 1 for i in range(n)]


def commitment_point(nullifier, secret):
    """tornado-core CommitmentHasher: Pedersen(496)(nullifier bits || secret bits)."""
    return pedersen_hash(bits_le(nullifier, 248) + bits_le(secret, 248))


def nullifier_hash_point(nullifier):
    return pedersen_hash(bits_le(nullifier, 248))
