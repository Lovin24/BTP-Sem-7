"""Faithful ports of the upstream notebook's preprocessing (duplicates and ties)."""
import numpy as np


def remove_duplicate_pr_re(pr, re):
    """Drop entity i if a later entity j has identical (Pr, Re). Returns a boolean keep-mask."""
    n = len(pr)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            if pr[i] == pr[j] and re[i] == re[j]:
                keep[i] = False
    return keep


def has_ties(v):
    return len(np.unique(v)) < len(v)


def resolve_ties(pr, re):
    """Upstream trick: mix Pr and Re with a growing epsilon until neither has ties.
    Returns (pr', re', epsilon_used)."""
    eps = 1e-20
    pr_, re_, used = pr, re, 0.0
    for _ in range(20):
        if not (has_ties(pr_) or has_ties(re_)):
            return pr_, re_, used
        pr_ = (1 - eps) * pr + eps * re
        re_ = eps * pr + (1 - eps) * re
        used = eps
        eps *= 10.0
    raise RuntimeError("could not resolve ties")
