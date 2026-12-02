# methods.py
# The two ways of finding the balanced F-score ranking:
#   - the closed form: median of the crossing points of all conflicting pairs
#   - our method: binary search on the recall weight w, counting disagreements with merge sort
# Each one is written twice, in plain Python and with NumPy.
#
# Everything works on u = 1/precision and v = 1/recall.
# 1/F_w = (1-w)*u + w*v, so ranking by decreasing F_w is ranking by increasing (1-w)*u + w*v.
# w = beta^2 / (1 + beta^2).

import math
import numpy as np


def prepare(p, r):
    # p, r: precision and recall of every method
    # 1. methods with no true positive (p = 0 or r = 0) are removed, they are last for every score
    # 2. methods with exactly the same (p, r) are merged into one
    # 3. the rest is sorted by precision (best first). if two methods have the same precision,
    #    the one with the better recall comes first
    # returns u, v (already in the precision order)
    p = np.asarray(p, dtype=float)
    r = np.asarray(r, dtype=float)
    keep = (p > 0) & (r > 0)
    u = 1.0 / p[keep]
    v = 1.0 / r[keep]
    uv = np.unique(np.column_stack([u, v]), axis=0)   # np.unique sorts by u, then by v
    return uv[:, 0].copy(), uv[:, 1].copy()


# ---------------------------------------------------------------- closed form

def closed_form_python(u, v):
    # crossing point of every conflicting pair, then the median
    n = len(u)
    t = []
    for i in range(n):
        ui, vi = u[i], v[i]
        for j in range(i + 1, n):
            du = ui - u[j]
            dv = vi - v[j]
            if du * dv < 0:                  # precision and recall order this pair differently
                t.append(du / (du - dv))
    t.sort()
    K = len(t)
    if K % 2 == 1:
        return t[K // 2]
    return (t[K // 2 - 1] + t[K // 2]) / 2


def crossing_points(u, v):
    # all the crossing points with NumPy, one row of the pairwise table at a time
    n = len(u)
    K = count_inversions(np.argsort(v, kind="stable"))
    t = np.empty(K)
    k = 0
    for i in range(n - 1):
        du = u[i] - u[i + 1:]
        dv = v[i] - v[i + 1:]
        conf = du * dv < 0
        du = du[conf]
        dv = dv[conf]
        t[k:k + len(du)] = du / (du - dv)
        k += len(du)
    return t


def closed_form_numpy(u, v):
    t = crossing_points(u, v)
    K = len(t)
    # median without sorting everything (and without a second copy of t)
    t.partition([(K - 1) // 2, K // 2])
    return float(t[(K - 1) // 2] + t[K // 2]) / 2


# ---------------------------------------------------------------- counting disagreements

def merge_count(a):
    # merge sort that also counts the inversions of the list a
    if len(a) <= 1:
        return a, 0
    mid = len(a) // 2
    left, x = merge_count(a[:mid])
    right, y = merge_count(a[mid:])
    merged = []
    count = x + y
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
            count += len(left) - i       # right[j] jumps over all the remaining left elements
    merged += left[i:]
    merged += right[j:]
    return merged, count


def count_inversions(a):
    # same thing with NumPy: bottom-up merge sort, all the blocks of one level are merged together
    b = np.asarray(a)
    n = len(b)
    top = n                                        # values used for padding, bigger than everything
    total = 0
    width = 1
    while width < n:
        # the length must be a multiple of the block size: pad with bigger values at the end
        # (they are after everything and bigger than everything, so they add no inversion)
        extra = -len(b) % (2 * width)
        if extra:
            b = np.concatenate([b, np.arange(top, top + extra)])
            top += extra
        blocks = b.reshape(-1, 2 * width)          # each row: two sorted halves
        order = np.argsort(blocks, axis=1, kind="stable")
        pos = np.empty_like(order)
        np.put_along_axis(pos, order, np.arange(2 * width)[None, :], axis=1)
        # a left element at index c ends at position pos: it jumped over pos - c right elements
        total += int(pos[:, :width].sum()) - blocks.shape[0] * (width * (width - 1) // 2)
        b = np.take_along_axis(blocks, order, axis=1).ravel()
        width *= 2
    return total


# ---------------------------------------------------------------- our method

def binary_search_python(u, v, lam=0.5, eps=1e-12):
    # eps: the search stops when the interval [lo, hi] is not longer than eps (eps = 1e-12 takes 40 steps)
    # u, v are in the precision order, so the precision rank of method i is i
    n = len(u)
    order = sorted(range(n), key=lambda i: v[i])
    K = merge_count(order)[1]                        # disagreements between precision and recall
    lo, hi = 0.0, 1.0
    while hi - lo > eps:
        w = (lo + hi) / 2
        order = sorted(range(n), key=lambda i: (1 - w) * u[i] + w * v[i])
        c = merge_count(order)[1]                    # disagreements between precision and F_w
        if c >= lam * K:
            hi = w
        else:
            lo = w
    return hi


def binary_search_numpy(u, v, lam=0.5, eps=1e-12, info=False):
    # the search stops when the interval [lo, hi] is not longer than eps (eps = 1e-12 takes 40 steps)
    K = count_inversions(np.argsort(v, kind="stable"))
    lo, hi = 0.0, 1.0
    c_hi = K
    while hi - lo > eps:
        w = (lo + hi) / 2
        c = count_inversions(np.argsort((1 - w) * u + w * v, kind="stable"))
        if c >= lam * K:
            hi, c_hi = w, c
        else:
            lo = w
    if info:
        return hi, K, c_hi                           # c_hi: disagreements with precision at hi
    return hi


# ---------------------------------------------------------------- small helpers

def ranking(u, v, w):
    # order of the methods for the recall weight w (best first), as indices in the precision order
    return np.argsort((1 - w) * u + w * v, kind="stable")


def disagreements(order1, order2):
    # number of pairs that two rankings order differently
    rank2 = np.empty(len(order2), dtype=np.int64)
    rank2[order2] = np.arange(len(order2))
    return count_inversions(rank2[order1])


def beta_from_w(w):
    return math.sqrt(w / (1 - w))
