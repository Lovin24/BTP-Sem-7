# The synthetic case studies of Pierard et al. (Sec. 4.1-4.5), repeated with the authors' code and with ours.
# Small samples (n = 3000): authors' code vs our binary search on the same data (beta, ranking, time).
# Large samples (n = 200000): our binary search only (the authors' code would need an n x n matrix of 320 GB).
# Usage: python case_studies.py <config> ...   configs: P1 P2 P3_0.1 P3_0.5 P4_0.1 P4_0.5 P5_0.1 P5_0.5
import json, os, sys, time, warnings
import numpy as np
import fastopt as fo
import utils as u
import authors_impl as au
warnings.filterwarnings("ignore")
OUT = "../data/case_studies.json"


def sample(cfg, n, rng):
    name, _, pi = cfg.partition("_")
    if name == "P1":                                   # uniform over all performances
        P = rng.dirichlet([1, 1, 1, 1], size=n); tp, fp, fn = P[:, 0], P[:, 1], P[:, 2]
    elif name == "P2":                                 # fixed P(tn) = 0 (detection), uniform otherwise
        P = rng.dirichlet([1, 1, 1], size=n); tp, fp, fn = P[:, 0], P[:, 1], P[:, 2]
    else:
        pi = float(pi)
        if name == "P3":
            fpr, tpr = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
        elif name == "P4":
            a, b = rng.uniform(0, 1, n), rng.uniform(0, 1, n); fpr, tpr = np.minimum(a, b), np.maximum(a, b)
        else:
            fpr, tpr = rng.uniform(0, pi, n), rng.uniform(pi, 1, n)
        tp, fp, fn = pi * tpr, (1 - pi) * fpr, pi * (1 - tpr)
    return tp / (tp + fp), tp / (tp + fn)


def strictly_opposite(g1, g2):
    """pairs ordered in opposite ways by keys g1 and g2 (ties in g1 are not counted), O(n log n)."""
    order = np.lexsort((g2, g1))
    r2 = np.empty(len(g2), dtype=np.int64); r2[np.argsort(g2, kind="stable")] = np.arange(len(g2))
    return fo.count_inversions_perm(r2[order])


def D(a, b):          # discordant pairs between two scores (no ties), O(n log n)
    return fo.inversions(-a, -b)


out = json.load(open(OUT)) if os.path.exists(OUT) else {}
for cfg in sys.argv[1:]:
    seed = abs(hash(cfg)) % 1000 if False else sum(map(ord, cfg))
    rng = np.random.default_rng(seed)
    res = dict(config=cfg)
    # ---- small sample: authors' code vs ours
    pr, re = sample(cfg, 3000, rng)
    t = time.perf_counter(); bsq_a = au.authors_pipeline(pr.copy(), re.copy()); res["t_auth"] = time.perf_counter() - t
    t = time.perf_counter(); p, r, _ = u.clean(pr, re); bsq_o = fo.bisection(p, r); res["t_ours"] = time.perf_counter() - t
    res.update(n_small=3000, bsq_auth=bsq_a, bsq_ours_small=bsq_o,
               opposite=int(strictly_opposite(1 / fo.f_beta_sq(p, r, bsq_a), 1 / fo.f_beta_sq(p, r, bsq_o))))
    # ---- large sample: ours only
    pr, re = sample(cfg, 200000, rng)
    t = time.perf_counter(); bsq, info = fo.bisection(pr, re, return_info=True); res["t_big"] = time.perf_counter() - t
    f1 = fo.f_beta_sq(pr, re, 1.0)
    N = 200000 * 199999 / 2
    m, A1 = info["m"], D(pr, f1)
    res.update(n_big=200000, bsq_big=bsq, m=m, tau_pr_re=1 - 2 * m / N, tau_pr_f1=1 - 2 * A1 / N,
               tau_f1_re=1 - 2 * (m - A1) / N, O_f1=1 - abs(2 * A1 - m) / (2 * m))
    out[cfg] = res
    print(json.dumps(res), flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
