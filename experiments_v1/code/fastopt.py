"""
Algorithms used in the paper.

Notation: for every method i we keep  y_i = 1/Pr_i  and  x_i = 1/Re_i.
With beta^2 = t >= 0,  1/F_t(i) = (y_i + t x_i) / (1 + t), so ordering methods by decreasing F_t is the
same as ordering them by increasing  g_t(i) = y_i + t x_i  (an affine function of t).

  * swap_points_* : the baseline of Pierard et al. (Eq. 11 + Eq. 12), Theta(n^2) time and memory.
  * inversions    : number of discordant pairs between two orderings, O(n log n).
  * bisection     : our search for the lambda-quantile of the swap points, O(n log n log(1/eps)).
"""
import numpy as np


# ---------------------------------------------------------------------------------------------
# Inversion counting (vectorised bottom-up merge sort, O(n log n) work, O(n) memory)
# ---------------------------------------------------------------------------------------------
def count_inversions_perm(seq):
    """Number of pairs i < j with seq[i] > seq[j]. seq: 1-D array of distinct integers 0..n-1."""
    a = np.asarray(seq, dtype=np.int64).copy()
    n = a.size
    inv = 0
    w = 1
    idx = np.arange(n, dtype=np.int64)
    while w < n:
        blk = idx // (2 * w)                      # id of the merged block of size 2w
        is_right = (idx // w) % 2 == 1            # second half of the merged block
        key = blk * n + a                         # globally sorted inside each half
        left_keys = key[~is_right]                # sorted (blocks increasing, values sorted in each)
        right_keys = key[is_right]
        left_blk = blk[~is_right]
        # number of left elements of the same block that are <= the right element
        pos = np.searchsorted(left_keys, right_keys, side="right")
        end = np.searchsorted(left_blk, blk[is_right], side="right")
        inv += int(np.sum(end - pos))             # left elements strictly greater
        a = np.sort(key) - blk * n                # merge: sort inside each block of size 2w
        w *= 2
    return inv


def inversions(first_key, second_key):
    """Discordant pairs between the order by first_key and the order by second_key (both ascending,
    no ties assumed in either key)."""
    order = np.argsort(first_key, kind="stable")
    ranks2 = np.empty(len(second_key), dtype=np.int64)
    ranks2[np.argsort(second_key, kind="stable")] = np.arange(len(second_key))
    return count_inversions_perm(ranks2[order])


# ---------------------------------------------------------------------------------------------
# Baseline: closed form of Pierard et al. (Eqs. 11-12)
# ---------------------------------------------------------------------------------------------
def swap_points_loop(pr, re):
    """Eq. 11 for every pair, plain Python double loop (reference implementation)."""
    th = []
    n = len(pr)
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(n):
            for j in range(i + 1, n):
                t = -(1 / pr[i] - 1 / pr[j]) / (1 / re[i] - 1 / re[j])
                if np.isfinite(t) and t >= 0:
                    th.append(t)
    return np.asarray(th)


def swap_points_numpy(pr, re):
    """Eq. 11 for every pair, one vectorised row at a time (fastest Theta(n^2) version we could write)."""
    y, x = 1 / pr, 1 / re
    parts = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(len(pr) - 1):
            t = -(y[i] - y[i + 1:]) / (x[i] - x[i + 1:])
            parts.append(t[np.isfinite(t) & (t >= 0)])
    return np.concatenate(parts) if parts else np.empty(0)


def closed_form(pr, re, lam=0.5, swap=swap_points_numpy):
    """beta^2 of Eq. 12 (lam = 0.5); for other lam the lam-quantile of the swap points."""
    th = swap(pr, re)
    if lam == 0.5:
        return float(np.median(th))
    k = int(np.ceil(lam * th.size))           # first index where at least lam*m swaps happened
    return float(np.partition(th, max(k - 1, 0))[max(k - 1, 0)])


# ---------------------------------------------------------------------------------------------
# Ours: bisection on b = beta^2/(1+beta^2) in [0, 1]
# ---------------------------------------------------------------------------------------------
def A_of_b(y, x, order_pr, b, counter):
    """A(b) = Kendall distance (number of discordant pairs) between Pr and F_b."""
    g = (1 - b) * y + b * x                   # = 1 / F_b, increasing order = decreasing F_b
    r = np.empty(g.size, dtype=np.int64)
    r[np.argsort(g, kind="stable")] = np.arange(g.size)
    return counter(r[order_pr])


def bisection(pr, re, lam=0.5, eps=1e-12, counter=count_inversions_perm, certify=True, return_info=False):
    """Smallest b (up to eps) with A(b) >= lam * m.  Returns beta^2 = b / (1 - b)."""
    y, x = 1 / pr, 1 / re
    order_pr = np.argsort(-pr, kind="stable")  # decreasing precision (on Pr itself: 1/Pr can round two
                                               # values that differ by one ulp to the same number)
    r_re = np.empty(len(re), dtype=np.int64)
    r_re[np.argsort(-re, kind="stable")] = np.arange(len(re))
    m = counter(r_re[order_pr])                # = d(Pr, Re), number of contested pairs
    target = lam * m
    lo, hi, steps = 0.0, 1.0, 0
    A_hi = m
    while hi - lo > eps:
        mid = 0.5 * (lo + hi)
        A = A_of_b(y, x, order_pr, mid, counter)
        steps += 1
        if A >= target:
            hi, A_hi = mid, A
        else:
            lo = mid
    # certification: A(hi) must be the smallest attainable value >= target, i.e. ceil(target)
    if certify:
        while A_hi > np.ceil(target) and hi - lo > 4 * np.finfo(float).eps:
            mid = 0.5 * (lo + hi)
            A = A_of_b(y, x, order_pr, mid, counter)
            steps += 1
            if A >= target:
                hi, A_hi = mid, A
            else:
                lo = mid
    bsq = hi / (1 - hi) if hi < 1 else np.inf
    if return_info:
        return bsq, dict(m=m, A=A_hi, steps=steps, b=hi)
    return bsq


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
def f_beta_sq(pr, re, bsq):
    return (1 + bsq) / (1 / pr + bsq / re)


def random_leaderboard(n, rng):
    """n performances drawn uniformly over all performances (Dirichlet(1,1,1,1)), as in Sec. 4.1 of
    Pierard et al.; returns (Pr, Re) without ties (probability one)."""
    P = rng.dirichlet([1, 1, 1, 1], size=n)          # TP, FP, FN, TN
    tp, fp, fn = P[:, 0], P[:, 1], P[:, 2]
    return tp / (tp + fp), tp / (tp + fn)

