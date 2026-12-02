# utils.py
# helper functions for our BTP on
# "What Is the Optimal Ranking Score Between Precision and Recall?" (Pierard et al., CVPR 2026)

import json
import numpy as np


def load_data(path):
    # reads the leaderboard json from the authors' repo -> confusion matrix counts of every team
    with open(path) as f:
        data = json.load(f)
    tp = np.array([data[k]["num_tp"] for k in data], dtype=float)
    fp = np.array([data[k]["num_fp"] for k in data], dtype=float)
    fn = np.array([data[k]["num_fn"] for k in data], dtype=float)
    tn = np.array([data[k]["num_tn"] for k in data], dtype=float)
    return list(data.keys()), tp, fp, fn, tn


def precision_recall(tp, fp, fn, tn):
    # the authors first turn counts into probabilities (divide by the total) and then compute Pr and Re.
    # mathematically it's the same thing, but the last digits of the floats change, so we do the same
    # to get exactly their numbers
    total = tp + fp + fn + tn
    tp, fp, fn = tp / total, fp / total, fn / total
    with np.errstate(divide="ignore", invalid="ignore"):
        pr = np.nan_to_num(tp / (tp + fp))   # team that predicts no positive at all -> Pr = 0 (like the authors)
        re = tp / (tp + fn)
    return pr, re


def clean(pr, re):
    # same preprocessing as the authors' notebook
    # 1. teams with exactly the same (Pr, Re) are the same point for ranking, keep only one
    #    (the last one, like the authors). a set makes this O(n) instead of comparing every pair
    keep = np.zeros(len(pr), dtype=bool)
    seen = set()
    for i in range(len(pr) - 1, -1, -1):
        if (pr[i], re[i]) not in seen:
            seen.add((pr[i], re[i]))
            keep[i] = True
    pr, re = pr[keep], re[keep]
    # 2. break the remaining ties by mixing a tiny bit of the other score
    #    (a tie on Pr gets decided by Re and the other way round)
    new_pr, new_re, eps = pr, re, 1e-20
    while len(set(new_pr)) < len(new_pr) or len(set(new_re)) < len(new_re):
        new_pr = (1 - eps) * pr + eps * re
        new_re = eps * pr + (1 - eps) * re
        eps *= 10
    return new_pr, new_re, keep


def f_beta(pr, re, b):
    # Eq. 1 of the paper written with b = beta^2 / (1 + beta^2)
    # b = 0 -> precision, b = 0.5 -> F1, b = 1 -> recall
    if b == 0:
        return pr.copy()
    if b == 1:
        return re.copy()
    with np.errstate(divide="ignore"):
        return 1 / ((1 - b) / pr + b / re)


def count_disagreements(s1, s2):
    # number of pairs of methods that s1 and s2 put in opposite order (Kendall distance before normalizing)
    # a pair tied by only one of the two scores counts as 1/2
    a = np.sign(s1[:, None] - s1[None, :])
    b = np.sign(s2[:, None] - s2[None, :])
    opposite = np.sum(a * b < 0) / 2
    one_tie = np.sum((a == 0) != (b == 0)) / 2
    return opposite + one_tie / 2


def swap_points(pr, re):
    # Eq. 11: for every pair, the beta^2 at which the two methods get the same F_beta
    # only theta >= 0 matter (those are the pairs where Pr and Re disagree)
    thetas = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(len(pr)):
            for j in range(i + 1, len(pr)):
                t = -(1 / pr[i] - 1 / pr[j]) / (1 / re[i] - 1 / re[j])
                if np.isfinite(t) and t >= 0:
                    thetas.append(t)
    return np.sort(thetas)


def optimality(pr, re, f):
    # degree of optimality O from the paper (Eqs. 13-16), computed from the two Kendall taus
    n = len(pr)
    pairs = n * (n - 1) / 2
    tau_pr_f = 1 - 2 * count_disagreements(pr, f) / pairs
    tau_f_re = 1 - 2 * count_disagreements(f, re) / pairs
    p_agree = (tau_pr_f + tau_f_re) / 2          # Eq. 13
    p_wrong = abs(tau_pr_f - tau_f_re) / 4       # Eq. 14
    return 1 - p_wrong / (1 - p_agree), tau_pr_f, tau_f_re   # Eq. 16


def count_inversions(first, second):
    # same as count_disagreements(first, second) but in O(n log n):
    # list the methods from best to worst by the first score, then count the pairs that the
    # second score puts the other way round (inversions), with merge sort.
    # assumes no ties in the first score (true after clean()); a tie in the second score counts 0 here
    # (it only happens exactly at a swap point)
    order = np.argsort(-first, kind="stable")

    def sort_count(a):
        if len(a) <= 1:
            return a, 0
        mid = len(a) // 2
        left, x = sort_count(a[:mid])
        right, y = sort_count(a[mid:])
        merged, i, j, count = [], 0, 0, x + y
        while i < len(left) and j < len(right):
            if left[i] >= right[j]:
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])       # right[j] beats everything left in `left`
                count += len(left) - i
                j += 1
        merged += left[i:] + right[j:]
        return merged, count

    return sort_count(list(second[order]))[1]
