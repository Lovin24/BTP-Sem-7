"""Kendall distance between score-induced rankings (paper Eq. 5).

d_tau(S1;S2) = 2/(n(n-1)) * sum_{i<j} disagree_ij(S1,S2),   tau = 1 - 2 d_tau.

Tie convention (ours; see lab/QUESTIONS.md Q2): a pair ordered one way by S1 and
the other way by S2 counts 1; a pair tied by exactly one of the two scores counts
1/2; otherwise 0. Without ties this is exactly Eq. 5. The half-count keeps the
geodesic identity (Eq. 6) exact at the swap points of F_beta. This is NOT scipy's
tau-b, which upstream uses (identical when there are no ties).
"""
import numpy as np


def _sign_matrix(s):
    s = np.asarray(s, dtype=float)
    return np.sign(s[:, None] - s[None, :])


def pairwise_disagreement(s1, s2):
    """Disagreement values in {0, 0.5, 1} for pairs i<j (row-major triu order)."""
    a, b = _sign_matrix(s1), _sign_matrix(s2)
    iu = np.triu_indices(len(a), k=1)
    a, b = a[iu], b[iu]
    out = np.zeros_like(a)
    out[a * b < 0] = 1.0
    out[(a == 0) ^ (b == 0)] = 0.5
    return out


def kendall_distance(s1, s2):
    """Normalized Kendall distance d_tau in [0, 1]. O(n^2) memory; fine for n up to a few thousand."""
    n = len(s1)
    if n < 2:
        return 0.0
    return float(pairwise_disagreement(s1, s2).sum() * 2.0 / (n * (n - 1)))


def kendall_tau(s1, s2):
    return 1.0 - 2.0 * kendall_distance(s1, s2)
