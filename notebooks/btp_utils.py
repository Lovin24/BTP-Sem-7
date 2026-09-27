"""All the math for the BTP, in one file.

Paper: Pierard, Deliege, Van Droogenbroeck, "What Is the Optimal Ranking Score Between
Precision and Recall? We Can Always Find It and It Is Rarely F1", CVPR 2026.

Notation (same as the paper):
  A "performance" is one method's confusion matrix, written as probabilities
  PTN, PFP, PFN, PTP (they sum to 1).
  Pr = precision = F_0,  Re = recall = F_inf,  b = beta^2 / (1 + beta^2).
  F_beta^-1 = (1-b) Pr^-1 + b Re^-1                                   (Eq. 1)
"""
import json
from fractions import Fraction

import numpy as np


# ----------------------------------------------------------------------------------
# 1. Loading data and turning counts into probabilities
# ----------------------------------------------------------------------------------

def load_leaderboard(path):
    """Read an upstream-style JSON leaderboard {id: {num_tn, num_fp, num_fn, num_tp, url}}.
    Returns (ids, tn, fp, fn, tp) as count arrays."""
    with open(path, encoding="utf8") as f:
        data = json.load(f)
    ids = list(data.keys())
    tn, fp, fn, tp = (np.array([data[i][k] for i in ids], dtype=float)
                      for k in ("num_tn", "num_fp", "num_fn", "num_tp"))
    return ids, tn, fp, fn, tp


def to_probabilities(tn, fp, fn, tp):
    """Counts -> probabilities (PTN, PFP, PFN, PTP), one row per method (Sec. 3.1)."""
    tot = tn + fp + fn + tp
    return tn / tot, fp / tot, fn / tot, tp / tot


# ----------------------------------------------------------------------------------
# 2. Scores: precision, recall, F_beta
# ----------------------------------------------------------------------------------

def beta_sq_to_b(beta_sq):
    """b = beta^2 / (1 + beta^2), the weight of Re in Eq. 1 (beta = inf gives b = 1)."""
    beta_sq = np.asarray(beta_sq, dtype=float)
    with np.errstate(invalid="ignore"):
        return np.where(np.isinf(beta_sq), 1.0, beta_sq / (1.0 + beta_sq))


def b_to_beta_sq(b):
    """Inverse of beta_sq_to_b: beta^2 = b / (1 - b)."""
    with np.errstate(divide="ignore"):
        return np.asarray(b, dtype=float) / (1.0 - np.asarray(b, dtype=float))


def precision(pfp, pfn, ptp):
    """Pr = PTP / (PTP + PFP) = F_0.  If a method predicts nothing positive (0/0),
    we set Pr = 0, like upstream (it is the limit of F_beta when beta -> 0)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.fmax(0.0, ptp / (ptp + pfp))


def recall(pfp, pfn, ptp):
    """Re = PTP / (PTP + PFN) = F_inf."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return ptp / (ptp + pfn)


def f_beta(pfp, pfn, ptp, beta_sq):
    """F_beta computed from the confusion matrix: PTP / (PTP + (1-b) PFP + b PFN).
    Same as Eq. 1, but gives 0 (not 0/0) when PTP = 0."""
    b = beta_sq_to_b(beta_sq)
    den = ptp + (1.0 - b) * pfp + b * pfn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, ptp / den, 0.0)


def f_beta_from_pr_re(pr, re, beta_sq):
    """F_beta computed directly from Pr and Re with Eq. 1 (this is how upstream does it).
    At the two ends we return exactly F_0 = Pr and F_inf = Re (avoids 0/0 when Pr = Re = 0)."""
    b = beta_sq_to_b(beta_sq)
    pr, re = np.asarray(pr, dtype=float), np.asarray(re, dtype=float)
    if b == 0.0:
        return pr.copy()
    if b == 1.0:
        return re.copy()
    with np.errstate(divide="ignore"):
        return 1.0 / ((1.0 - b) / pr + b / re)


def ranks(values):
    """Rank 1 = best (highest score). Tied methods get the average of their ranks
    (same as upstream's values_to_ranks). This is the ranking of Eq. 3."""
    v = np.asarray(values, dtype=float)
    better = (v[None, :] > v[:, None]).sum(axis=1)       # methods strictly better
    equal = (v[None, :] == v[:, None]).sum(axis=1)       # includes the method itself
    return better + (equal + 1) / 2.0


# ----------------------------------------------------------------------------------
# 3. Kendall distance between two rankings (Eq. 5)
# ----------------------------------------------------------------------------------

def pair_disagreements(s1, s2):
    """For every pair of methods (i<j): does score s1 order them differently from s2?
    1   = opposite order,
    1/2 = tied by exactly one of the two scores (OUR tie convention, see notebook 02),
    0   = same order (or tied by both).
    Returns one value per pair, in the order of np.triu_indices(n, 1)."""
    a = np.sign(np.subtract.outer(s1, s1))
    b = np.sign(np.subtract.outer(s2, s2))
    i, j = np.triu_indices(len(s1), k=1)
    a, b = a[i, j], b[i, j]
    out = np.zeros(len(a))
    out[a * b < 0] = 1.0
    out[(a == 0) ^ (b == 0)] = 0.5
    return out


def kendall_distance(s1, s2):
    """Normalized Kendall distance d_tau (Eq. 5): the fraction of pairs that the two
    scores order differently. 0 = same ranking, 1 = reversed ranking."""
    n = len(s1)
    return float(pair_disagreements(s1, s2).sum() * 2.0 / (n * (n - 1)))


def kendall_tau(s1, s2):
    """Kendall rank correlation tau = 1 - 2 d_tau (Sec. 3.3). Without ties this equals
    scipy.stats.kendalltau."""
    return 1.0 - 2.0 * kendall_distance(s1, s2)


def num_disagreeing_pairs(s1, s2):
    """Number of pairs (with ties counted as 1/2) ordered differently: d_tau * n(n-1)/2."""
    return float(pair_disagreements(s1, s2).sum())


# ----------------------------------------------------------------------------------
# 4. Swap points and the optimal beta (Eqs. 11, 12)
# ----------------------------------------------------------------------------------

def swap_points(pfp, pfn, ptp):
    """Eq. 11: for each pair (i, j), the value of beta^2 where F_beta(Pi) = F_beta(Pj):
        theta = -(PTP_i PFP_j - PTP_j PFP_i) / (PTP_i PFN_j - PTP_j PFN_i).
    Keeps only finite theta >= 0 (the pairs that really swap). Sorted."""
    i, j = np.triu_indices(len(ptp), k=1)
    num = ptp[i] * pfp[j] - ptp[j] * pfp[i]
    den = ptp[i] * pfn[j] - ptp[j] * pfn[i]
    with np.errstate(invalid="ignore", divide="ignore"):
        theta = -num / den
    return np.sort(theta[np.isfinite(theta) & (theta >= 0)])


def swap_points_from_pr_re(pr, re):
    """Same as Eq. 11 but written with Pr and Re (as upstream does):
        theta = -(1/Pr_i - 1/Pr_j) / (1/Re_i - 1/Re_j)."""
    i, j = np.triu_indices(len(pr), k=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        theta = -(1 / pr[i] - 1 / pr[j]) / (1 / re[i] - 1 / re[j])
    return np.sort(theta[np.isfinite(theta) & (theta >= 0)])


def optimal_beta_sq(theta):
    """Eq. 12: beta_*^2 = median of the swap points (midpoint if their number is even)."""
    return float(np.median(theta))


def frechet_variance(pr, re, f):
    """Eq. 8: d_tau(Pr;F)^2 + d_tau(F;Re)^2. The optimal F_beta minimizes this."""
    return kendall_distance(pr, f) ** 2 + kendall_distance(f, re) ** 2


# ----------------------------------------------------------------------------------
# 5. Baselines: the beta^2 that each method would choose
# ----------------------------------------------------------------------------------

def beta_sq_sivf(pfn, ptp):
    """SIVF (skew-insensitive F1) ranks like F_beta with beta^2 = pi_- / pi_+ (Sec. 2.2.2).
    Exact only if all methods share the same class priors; otherwise we use the mean prior."""
    pos = float(np.mean(pfn + ptp))
    return (1.0 - pos) / pos


def beta_sq_heuristic(pfp, pfn):
    """Eq. 22 heuristic: beta^2 = E[PFP] / E[PFN] (average over the methods)."""
    return float(np.sum(pfp) / np.sum(pfn))


def priors_are_fixed(pfn, ptp):
    """True if every method was evaluated with the same positive prior pi_+ = PFN + PTP."""
    pos = pfn + ptp
    return bool(np.isclose(pos.min(), pos.max()))


# ----------------------------------------------------------------------------------
# 6. Degree of optimality (Eqs. 13-16)
# ----------------------------------------------------------------------------------

def degree_of_optimality(tau_pr_f, tau_f_re):
    """From tau(Pr;F) and tau(F;Re) only:
    P(agree) = (tau(Pr;F) + tau(F;Re)) / 2   Eq. 13: pairs where Pr and Re agree (no choice)
    P(cross) = |tau(Pr;F) - tau(F;Re)| / 4   Eq. 14: pairs where F makes the wrong choice
    P(check) = 1 - P(agree) - P(cross)       Eq. 15: pairs where F makes the right choice
    O        = 1 - P(cross) / (1 - P(agree)) Eq. 16: share of right choices among real choices"""
    p_agree = (tau_pr_f + tau_f_re) / 2.0
    p_cross = abs(tau_pr_f - tau_f_re) / 4.0
    p_check = 1.0 - p_agree - p_cross
    O = 1.0 - p_cross / (1.0 - p_agree) if p_agree < 1.0 else float("nan")
    return dict(p_agree=p_agree, p_cross=p_cross, p_check=p_check, O=O)


def evaluate(pr, re, f, beta_sq, name):
    """One row of the standard comparison table for a score f = F_beta with this beta^2."""
    t1, t2 = kendall_tau(pr, f), kendall_tau(f, re)
    row = dict(method=name, beta=float(np.sqrt(beta_sq)), beta_sq=float(beta_sq),
               tau_pr_f=t1, tau_f_re=t2)
    row.update(degree_of_optimality(t1, t2))
    return row


def compare_methods(pr, re, betas, fbeta=None):
    """The standard table: evaluate every {name: beta^2} on the SAME set of methods.
    fbeta(beta_sq) -> scores; defaults to Eq. 1 on (pr, re)."""
    if fbeta is None:
        fbeta = lambda bsq: f_beta_from_pr_re(pr, re, bsq)
    return [evaluate(pr, re, fbeta(bsq), bsq, name) for name, bsq in betas.items()]


def baseline_betas(pfp, pfn, ptp, theta):
    """The four beta^2 values every new idea must be compared against."""
    return {"F1": 1.0,
            "SIVF": beta_sq_sivf(pfn, ptp),
            "Heuristic Eq. 22": beta_sq_heuristic(pfp, pfn),
            "Optimal Eq. 12": optimal_beta_sq(theta)}


# ----------------------------------------------------------------------------------
# 7. Upstream preprocessing (duplicates and ties), copied so we match upstream exactly
# ----------------------------------------------------------------------------------

def remove_duplicates(pr, re):
    """Drop method i if a later method j has exactly the same (Pr, Re). Returns a keep-mask."""
    n = len(pr)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            if pr[i] == pr[j] and re[i] == re[j]:
                keep[i] = False
    return keep


def has_ties(v):
    """True if two methods have exactly the same value."""
    return len(np.unique(v)) < len(v)


def break_ties_like_upstream(pr, re):
    """Upstream trick: Pr' = (1-eps) Pr + eps Re, Re' = eps Pr + (1-eps) Re, with eps growing
    from 1e-20 until no ties remain. A pair tied in Pr gets ordered by Re (and vice versa).
    Returns (pr', re', eps_used)."""
    eps, pr_, re_, used = 1e-20, pr, re, 0.0
    for _ in range(20):
        if not (has_ties(pr_) or has_ties(re_)):
            return pr_, re_, used
        pr_ = (1 - eps) * pr + eps * re
        re_ = eps * pr + (1 - eps) * re
        used, eps = eps, eps * 10.0
    raise RuntimeError("could not resolve ties")


# ----------------------------------------------------------------------------------
# 8. Exact arithmetic (fractions), to detect ties without floating-point noise
# ----------------------------------------------------------------------------------
# With floats, two scores that are mathematically equal (e.g. 2/3 and 2/3 computed in two
# different ways) can differ by 1e-17, so a tie is missed. From the integer counts we can
# compute everything exactly with Python's Fraction.

def exact_levels(values):
    """Replace exact values (Fractions) by integer levels 0, 1, 2, ... that keep the same order
    and the same ties. The Kendall functions above can then be used on the result."""
    order = {v: k for k, v in enumerate(sorted(set(values)))}
    return np.array([order[v] for v in values], dtype=float)


def precision_exact(tp, fp):
    """Pr = TP / (TP + FP) as exact Fractions (0 if TP + FP = 0, like precision())."""
    return [Fraction(int(t), int(t + f)) if t + f > 0 else Fraction(0) for t, f in zip(tp, fp)]


def recall_exact(tp, fn):
    """Re = TP / (TP + FN) as exact Fractions."""
    return [Fraction(int(t), int(t + n)) for t, n in zip(tp, fn)]


def f_beta_exact(tp, fp, fn, beta_sq):
    """F_beta = TP / (TP + (1-b) FP + b FN) as exact Fractions (Eq. 1). beta_sq: Fraction or int."""
    b = Fraction(beta_sq) / (1 + Fraction(beta_sq))
    out = []
    for t, f, n in zip(tp, fp, fn):
        den = int(t) + (1 - b) * int(f) + b * int(n)
        out.append(Fraction(int(t)) / den if den > 0 else Fraction(0))
    return out


def swap_points_exact(tp, fp, fn):
    """Eq. 11 with exact Fractions, from counts (theta does not change if all counts of a
    method are scaled). Returns a list of (i, j, theta) for the pairs with a finite theta >= 0."""
    out = []
    for i, j in zip(*np.triu_indices(len(tp), k=1)):
        num = int(tp[i]) * int(fp[j]) - int(tp[j]) * int(fp[i])
        den = int(tp[i]) * int(fn[j]) - int(tp[j]) * int(fn[i])
        if den != 0 and Fraction(-num, den) >= 0:
            out.append((int(i), int(j), Fraction(-num, den)))
    return out
