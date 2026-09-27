"""Degree of optimality (paper Eqs. 13-16) and the standard all-baselines comparison."""
import numpy as np

from . import optimal
from .kendall import kendall_tau
from .metrics import f_beta, precision, recall


def degree_of_optimality(tau_pr_f, tau_f_re):
    """From tau(Pr;F) and tau(F;Re) only, as in the paper.

    P(agree) = (tau(Pr;F) + tau(F;Re)) / 2        (Eq. 13, via Eq. 7)
    P(cross) = |tau(Pr;F) - tau(F;Re)| / 4        (Eq. 14)
    P(check) = 1 - P(agree) - P(cross)            (Eq. 15)
    O        = 1 - P(cross) / (1 - P(agree))      (Eq. 16)
    """
    p_agree = (tau_pr_f + tau_f_re) / 2.0
    p_cross = abs(tau_pr_f - tau_f_re) / 4.0
    p_check = 1.0 - p_agree - p_cross
    O = 1.0 - p_cross / (1.0 - p_agree) if p_agree < 1.0 else float("nan")
    return dict(p_agree=p_agree, p_cross=p_cross, p_check=p_check, O=O)


def evaluate_ranking(pr, re, f, beta_sq, name):
    tau_pr_re = kendall_tau(pr, re)
    tau_pr_f = kendall_tau(pr, f)
    tau_f_re = kendall_tau(f, re)
    row = dict(method=name, beta_sq=float(beta_sq), beta=float(np.sqrt(beta_sq)),
               tau_pr_re=tau_pr_re, tau_pr_f=tau_pr_f, tau_f_re=tau_f_re,
               geodesic_residual=(1 + tau_pr_re) - (tau_pr_f + tau_f_re))
    row.update(degree_of_optimality(tau_pr_f, tau_f_re))
    return row


def baseline_beta_sqs(ptn, pfp, pfn, ptp):
    """The four mandatory beta^2 choices (see CLAUDE.md rules)."""
    theta = optimal.swap_points(pfp, pfn, ptp)
    return {
        "F1": optimal.beta_sq_f1(),
        "SIVF": optimal.beta_sq_sivf(ptn, pfp, pfn, ptp),
        "Heuristic_Eq22": optimal.beta_sq_heuristic(pfp, pfn),
        "Optimal_Eq12": optimal.beta_sq_optimal(theta),
    }, theta


def compare_baselines(ptn, pfp, pfn, ptp, extra=None):
    """Evaluate all baselines (+ optional extra {name: beta_sq}) on the SAME set.
    Returns a list of dict rows with O, tau(Pr;F), tau(F;Re), beta, ..."""
    pr, re = precision(pfp, pfn, ptp), recall(pfp, pfn, ptp)
    choices, theta = baseline_beta_sqs(ptn, pfp, pfn, ptp)
    choices.update(extra or {})
    fixed = optimal.priors_are_fixed(pfn, ptp)
    rows = []
    for name, bsq in choices.items():
        r = evaluate_ranking(pr, re, f_beta(pfp, pfn, ptp, bsq), bsq, name)
        r.update(n=len(ptp), num_swaps=len(theta), priors_fixed=fixed)
        rows.append(r)
    return rows
