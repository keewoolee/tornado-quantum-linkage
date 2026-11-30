"""Tornado Cash notes, modeled at the level of discrete logarithms.

tornado-core (circuits/withdraw.circom) computes
    commitment    = Pedersen(496)(nullifier bits || secret bits).x
    nullifierHash = Pedersen(248)(nullifier bits).x
with nullifier and secret random 248-bit integers, bits little-endian.

circomlib's Pedersen hash (the commit pinned by tornado-core) splits the input
into 4-bit windows. Window (b0, b1, b2, b3) encodes the digit
    (1 - 2*b3) * (1 + b0 + 2*b1 + 4*b2)   in {+-1, ..., +-8}.
Windows are grouped into segments of 50. Window j of segment t contributes
digit * 32^j * BASE[t]. So with P_t = BASE[t]:
    C = S0*P0 + S1*P1 + S2*P2,   N = S0'*P0 + S1'*P1,
where S_t is the integer sum over segment t.

A quantum attacker computes logs to base P1. We do not simulate the curve or
Shor's algorithm. We sample mu = log P0 and lam = log P2 uniformly from Z_r and
compute log C and log N from the note bits. The x-coordinate determines a
prime-order-subgroup point uniquely, so nothing is lost by publishing x only.
"""

R_ORDER = 2736030358979909402780800718157159386076813972158567259200215660948447373041
SEGMENT_WINDOWS = 50
NOTE_BITS = 248
N_SECRET_DIGITS = NOTE_BITS // 4  # 62


def window_digits(x, nbits):
    """Signed digits of the 4-bit windows of x (little-endian bits)."""
    out = []
    for k in range(nbits // 4):
        b0, b1, b2, b3 = ((x >> (4 * k + i)) & 1 for i in range(4))
        out.append((1 - 2 * b3) * (1 + b0 + 2 * b1 + 4 * b2))
    return out


def segment_scalars(digits):
    """S_t = sum over segment t of digit * 32^j: the hash is sum_t S_t * P_t."""
    S = [0] * ((len(digits) - 1) // SEGMENT_WINDOWS + 1)
    for k, d in enumerate(digits):
        seg, j = divmod(k, SEGMENT_WINDOWS)
        S[seg] += (32 ** j) * d
    return S


def pedersen_log(digits, base_logs):
    """log_{P1} of the Pedersen hash of the given window digits."""
    return sum(b * s for b, s in zip(base_logs, segment_scalars(digits))) % R_ORDER


class Instance:
    """One Tornado deployment: fixed generators, given by their logs."""

    def __init__(self, rng):
        self.mu = rng.randrange(1, R_ORDER)   # log_{P1} P0
        self.lam = rng.randrange(1, R_ORDER)  # log_{P1} P2
        self.base_logs = [self.mu, 1, self.lam]

    @staticmethod
    def random_note(rng):
        return rng.getrandbits(NOTE_BITS), rng.getrandbits(NOTE_BITS)

    def log_commitment(self, nullifier, secret):
        x = nullifier | (secret << NOTE_BITS)  # in[i] = n_i, in[248+i] = s_i
        return pedersen_log(window_digits(x, 2 * NOTE_BITS), self.base_logs)

    def log_nullifier_hash(self, nullifier):
        return pedersen_log(window_digits(nullifier, NOTE_BITS), self.base_logs)

    def weights(self):
        """delta = log C - log N = sum_j w_j m_j (mod r), m = secret digits.

        Secret windows 0..37 sit at positions 12..49 of segment 1 (weight
        32^(12+j) = 2^(60+5j)); secret windows 38..61 sit at positions 0..23
        of segment 2 (weight lam * 32^j)."""
        r = R_ORDER
        return ([pow(2, 60 + 5 * j, r) for j in range(38)]
                + [self.lam * pow(2, 5 * j, r) % r for j in range(24)])
