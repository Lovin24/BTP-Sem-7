# Pipeline of the authors' reference notebook (code_for_finite_sets_of_performances.ipynb,
# github.com/pierard/cvpr-2026-optimal-tradeoff-precision-recall), copied without algorithmic changes.
# Only the print/display calls were removed so that the timing measures the computation alone.
import numpy as np


def remove_duplicates(pr, re):
    N = max(len(pr), len(re))
    keep = np.zeros(N, dtype=bool)
    for i in range(N):
        keep[i] = True
        for j in range(N):
            if j <= i:
                continue
            same = True
            for score in [pr, re]:
                if score[i] != score[j]:
                    same = False
            if same:
                keep[i] = False
    return pr[keep], re[keep]


def has_ties(vals):
    return len(np.unique(vals)) < len(vals)


def resolve_ties(pr, re):
    pr_, re_ = pr, re
    epsilon = 1e-20
    for _ in range(20):
        if has_ties(pr_) or has_ties(re_):
            pr_ = (1 - epsilon) * pr + epsilon * re
            re_ = epsilon * pr + (1 - epsilon) * re
            epsilon *= 10.0
        else:
            return pr_, re_
    assert False


def get_swaps_beta_sq(pr, re):
    N = max(len(pr), len(re))
    theta = np.empty([N, N])
    for i in range(N):
        for j in range(N):
            if i < j:
                theta[i, j] = np.nan
                continue
            inv_pr_i = 1.0 / pr[i]
            inv_pr_j = 1.0 / pr[j]
            inv_re_i = 1.0 / re[i]
            inv_re_j = 1.0 / re[j]
            theta[i, j] = - (inv_pr_i - inv_pr_j) / (inv_re_i - inv_re_j)
    theta = theta.flatten()
    theta = theta[np.isfinite(theta)]
    theta = theta[theta >= 0]
    theta = np.sort(theta)
    return theta


def authors_pipeline(pr, re):
    """Full pipeline of the reference notebook: preprocessing, Eq. (11), Eq. (12). Returns beta^2."""
    pr, re = remove_duplicates(pr, re)
    pr, re = resolve_ties(pr, re)
    theta = get_swaps_beta_sq(pr, re)
    return float(np.median(theta))


def authors_core(pr, re):
    """Only Eqs. (11)-(12) of the reference notebook (input assumed already clean)."""
    return float(np.median(get_swaps_beta_sq(pr, re)))
