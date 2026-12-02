# synthetic.py
# Random leaderboards for the scaling study. make(kind, n, seed) gives the precision and the
# recall of n methods. The same (kind, n, seed) always gives the same leaderboard.

import numpy as np

KINDS = ["uniform", "correlated", "anticorrelated", "clustered", "imbalanced"]


def make(kind, n, seed=0):
    rng = np.random.default_rng([seed, KINDS.index(kind), n])
    if kind == "uniform":
        # precision and recall independent
        p = rng.uniform(0.01, 1, n)
        r = rng.uniform(0.01, 1, n)
    elif kind == "correlated":
        # good methods are good for both scores
        x = rng.uniform(0.1, 0.9, n)
        p = x + rng.normal(0, 0.05, n)
        r = x + rng.normal(0, 0.05, n)
    elif kind == "anticorrelated":
        # methods along a precision-recall tradeoff: more recall means less precision
        x = rng.uniform(0.1, 0.9, n)
        p = x + rng.normal(0, 0.05, n)
        r = 1 - x + rng.normal(0, 0.05, n)
    elif kind == "clustered":
        # five families of similar methods
        centers = rng.uniform(0.2, 0.8, (5, 2))
        c = rng.integers(0, 5, n)
        p = centers[c, 0] + rng.normal(0, 0.03, n)
        r = centers[c, 1] + rng.normal(0, 0.03, n)
    elif kind == "imbalanced":
        # 1% of positive samples: random true positive rate and (small) false positive rate
        prior = 0.01
        tpr = rng.uniform(0.01, 1, n)
        fpr = rng.uniform(0.0001, 0.05, n)
        p = prior * tpr / (prior * tpr + (1 - prior) * fpr)
        r = tpr
    return np.clip(p, 0.001, 1), np.clip(r, 0.001, 1)
