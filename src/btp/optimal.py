"""Swap points, closed-form optimum and baselines (paper Eqs. 11, 12, 22; SIVF)."""
import numpy as np


def swap_points(pfp, pfn, ptp):
    """theta(Pi,Pj) for all i<j (Eq. 11), keeping only finite theta >= 0, sorted.

    theta = -(PTP_i PFP_j - PTP_j PFP_i) / (PTP_i PFN_j - PTP_j PFN_i);
    F_beta(Pi) = F_beta(Pj) iff beta^2 = theta.
    """
    pfp, pfn, ptp = (np.asarray(x, dtype=float) for x in (pfp, pfn, ptp))
    i, j = np.triu_indices(len(ptp), k=1)
    num = ptp[i] * pfp[j] - ptp[j] * pfp[i]
    den = ptp[i] * pfn[j] - ptp[j] * pfn[i]
    with np.errstate(invalid="ignore", divide="ignore"):
        theta = -num / den
    return np.sort(theta[np.isfinite(theta) & (theta >= 0)])


def swap_points_from_pr_re(pr, re):
    """Same via -(1/Pr_i - 1/Pr_j) / (1/Re_i - 1/Re_j), exactly as upstream computes it."""
    pr, re = np.asarray(pr, dtype=float), np.asarray(re, dtype=float)
    i, j = np.triu_indices(len(pr), k=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        theta = -(1 / pr[i] - 1 / pr[j]) / (1 / re[i] - 1 / re[j])
    return np.sort(theta[np.isfinite(theta) & (theta >= 0)])


def beta_sq_optimal(theta):
    """Eq. 12: beta_*^2 = median of swap points (np.median: midpoint for an even count)."""
    return float(np.median(theta)) if len(theta) else float("nan")


def beta_sq_f1():
    return 1.0


def priors_are_fixed(pfn, ptp):
    pos = np.asarray(pfn, dtype=float) + np.asarray(ptp, dtype=float)
    return bool(np.isclose(pos.min(), pos.max()))


def beta_sq_sivf(ptn, pfp, pfn, ptp):
    """SIVF ranks like F_beta with beta^2 = pi_-/pi_+ (exact only for fixed priors).
    If priors vary across the set we use the mean prior; callers must flag it."""
    pos = float(np.mean(np.asarray(pfn, dtype=float) + np.asarray(ptp, dtype=float)))
    return (1.0 - pos) / pos


def beta_sq_heuristic(pfp, pfn):
    """Eq. 22: beta^2 = E[PFP] / E[PFN]."""
    return float(np.sum(pfp) / np.sum(pfn))
