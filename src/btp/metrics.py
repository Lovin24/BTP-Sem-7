"""Scores on two-class confusion matrices (paper Sec. 3.1, Eq. 1)."""
import numpy as np


def normalize(tn, fp, fn, tp):
    """Counts -> probabilities (PTN, PFP, PFN, PTP), each performance summing to 1."""
    tn, fp, fn, tp = (np.asarray(x, dtype=float) for x in (tn, fp, fn, tp))
    tot = tn + fp + fn + tp
    return tn / tot, fp / tot, fn / tot, tp / tot


def beta_sq_to_b(beta_sq):
    beta_sq = np.asarray(beta_sq, dtype=float)
    with np.errstate(invalid="ignore"):
        return np.where(np.isinf(beta_sq), 1.0, beta_sq / (1.0 + beta_sq))


def b_to_beta_sq(b):
    b = np.asarray(b, dtype=float)
    with np.errstate(divide="ignore"):
        return b / (1.0 - b)


def precision(pfp, pfn, ptp):
    """Pr = F_0 = PTP / (PTP + PFP). Undefined (0/0) -> 0, as upstream does
    (limit of F_beta as beta -> 0 when pi_+ > 0)."""
    ptp, pfp = np.asarray(ptp, dtype=float), np.asarray(pfp, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        pr = ptp / (ptp + pfp)
    return np.fmax(0.0, pr)


def recall(pfp, pfn, ptp):
    """Re = F_inf = PTP / (PTP + PFN)."""
    ptp, pfn = np.asarray(ptp, dtype=float), np.asarray(pfn, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return ptp / (ptp + pfn)


def f_beta(pfp, pfn, ptp, beta_sq):
    """F_beta from the confusion matrix: PTP / (PTP + (1-b) PFP + b PFN).

    Equivalent to Eq. 1, F_beta^-1 = (1-b) Pr^-1 + b Re^-1, but returns 0 when
    PTP = 0 instead of 0/0.
    """
    b = beta_sq_to_b(beta_sq)
    ptp, pfp, pfn = (np.asarray(x, dtype=float) for x in (ptp, pfp, pfn))
    den = ptp + (1.0 - b) * pfp + b * pfn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, ptp / den, 0.0)


def f_beta_from_pr_re(pr, re, beta_sq):
    """Eq. 1 directly on (Pr, Re), exactly as the upstream notebook does."""
    b = beta_sq_to_b(beta_sq)
    with np.errstate(divide="ignore"):
        return 1.0 / ((1.0 - b) / np.asarray(pr) + b / np.asarray(re))


def priors(ptn, pfp, pfn, ptp):
    """(pi_-, pi_+) per performance."""
    pos = np.asarray(pfn, dtype=float) + np.asarray(ptp, dtype=float)
    return 1.0 - pos, pos
