import numpy as np
import pytest

from btp import kendall, metrics, optimal, optimality


def random_set(n, seed):
    rng = np.random.default_rng(seed)
    return tuple(rng.dirichlet(np.ones(4), size=n).T)  # ptn, pfp, pfn, ptp


def test_fbeta_forms_agree():
    ptn, pfp, pfn, ptp = random_set(50, 0)
    pr, re = metrics.precision(pfp, pfn, ptp), metrics.recall(pfp, pfn, ptp)
    for bsq in [0.0, 0.3, 1.0, 4.0]:
        np.testing.assert_allclose(metrics.f_beta(pfp, pfn, ptp, bsq),
                                   metrics.f_beta_from_pr_re(pr, re, bsq), rtol=1e-12)
    np.testing.assert_allclose(metrics.f_beta(pfp, pfn, ptp, 0.0), pr)
    np.testing.assert_allclose(metrics.f_beta(pfp, pfn, ptp, np.inf), re)


def test_kendall_matches_scipy_without_ties():
    from scipy.stats import kendalltau
    rng = np.random.default_rng(1)
    a, b = rng.random(40), rng.random(40)
    assert kendall.kendall_tau(a, b) == pytest.approx(kendalltau(a, b).statistic, abs=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_geodesic_property_eq6(seed):
    ptn, pfp, pfn, ptp = random_set(30, seed)
    pr, re = metrics.precision(pfp, pfn, ptp), metrics.recall(pfp, pfn, ptp)
    d = kendall.kendall_distance(pr, re)
    theta = optimal.swap_points(pfp, pfn, ptp)
    # including exactly at swap points (ties in F_beta, half-count convention)
    for bsq in list(np.geomspace(1e-3, 1e3, 25)) + list(theta[:5]):
        f = metrics.f_beta(pfp, pfn, ptp, bsq)
        assert kendall.kendall_distance(pr, f) + kendall.kendall_distance(f, re) == pytest.approx(d, abs=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_swap_points_eq11(seed):
    ptn, pfp, pfn, ptp = random_set(25, seed)
    pr, re = metrics.precision(pfp, pfn, ptp), metrics.recall(pfp, pfn, ptp)
    theta = optimal.swap_points(pfp, pfn, ptp)
    # one swap per discordant (Pr,Re) pair
    n = len(ptp)
    assert len(theta) == round(kendall.kendall_distance(pr, re) * n * (n - 1) / 2)
    np.testing.assert_allclose(theta, optimal.swap_points_from_pr_re(pr, re), rtol=1e-9)
    for t in theta[:10]:
        f = metrics.f_beta(pfp, pfn, ptp, t)
        # at beta^2 = theta at least one pair ties (up to fp error)
        diffs = np.abs(f[:, None] - f[None, :])[np.triu_indices(n, 1)]
        assert diffs.min() < 1e-12


@pytest.mark.parametrize("seed", range(5))
def test_eq12_minimizes_frechet_variance(seed):
    ptn, pfp, pfn, ptp = random_set(20, seed)
    pr, re = metrics.precision(pfp, pfn, ptp), metrics.recall(pfp, pfn, ptp)
    theta = optimal.swap_points(pfp, pfn, ptp)
    bsq_star = optimal.beta_sq_optimal(theta)

    def var(bsq):
        f = metrics.f_beta(pfp, pfn, ptp, bsq)
        return kendall.kendall_distance(pr, f) ** 2 + kendall.kendall_distance(f, re) ** 2

    # candidates: one point inside each interval between swaps, plus the swap points
    edges = np.concatenate([[0], theta, [theta[-1] * 2 + 1]])
    cands = list((edges[:-1] + edges[1:]) / 2) + list(theta)
    assert var(bsq_star) <= min(var(c) for c in cands) + 1e-12


def test_degree_of_optimality_extremes():
    assert optimality.degree_of_optimality(0.5, 0.5)["O"] == pytest.approx(1.0)
    # F equal to Re ranking: tau(F;Re)=1, tau(Pr;F)=tau(Pr;Re)=t -> O = 0.5
    t = 0.2
    assert optimality.degree_of_optimality(t, 1.0)["O"] == pytest.approx(0.5)
