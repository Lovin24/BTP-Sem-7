# STATUS (snapshot, overwritten every session). Last update: 2026-09-27 12:17

## Current goal
Workspace set up and upstream reproduced (E001). Next: extend beyond the single CADA-RRE
leaderboard: reproduce the paper's Table 1 distribution case studies numerically, and study
tie handling.

## What works
- Workspace layout, git repo (`upstream/` is git-ignored and read-only), Python 3.12 venv in `.venv/`.
- `src/btp` package: Pr/Re/F_beta, Kendall distance, swap points (Eq. 11), Eq. 12 optimum,
  baselines (F1, SIVF, Eq. 22), degree of optimality O (Eqs. 13-16), `compare_baselines()`.
- 18 unit tests pass (Eq. 6 geodesic, Eq. 11, Eq. 12 minimizes Eq. 8 on tie-free sets).
- The upstream notebook runs headless, and all 13 of its key numbers are reproduced exactly by our code.

## What is broken / open
- With ties in Pr or Re (CADA-RRE has 8 tied pairs out of 120), Eq. 12 is not the exact
  minimizer of the Fréchet variance under our half-count tie convention (grid optimum b = 0.175
  vs Eq. 12 b = 0.154). The tie convention changes O (e.g. F1: 0.616 upstream vs 0.691 ours).
  Waiting on Q2/Q3.
- The PCA manifold plot (Fig. 3b) is not re-implemented in src (only via the upstream notebook).
- SIVF with non-fixed priors uses the mean prior (a convention, flagged in outputs).
- The CDnet 2014 data (53 videos, the paper's main real-data study) is not in upstream; we need to find it.

## Latest key numbers (CADA-RRE, 16 deduplicated entities; results/2026-09-27_e001_reproduce_upstream/)

| method | beta | tau(Pr;F) upstream / ours | tau(F;Re) upstream / ours | O upstream-ties | O half-count ties |
|---|---|---|---|---|---|
| F1 | 1.000 | 0.367 / 0.367 | 0.917 / 0.850 | 0.616 | 0.691 |
| SIVF | 1.314 | n/a / 0.292 | n/a / 0.925 | n/a | 0.596 |
| Heuristic Eq. 22 | 0.789 | n/a / 0.425 | n/a / 0.792 | n/a | 0.766 |
| Optimal Eq. 12 | 0.426 | 0.633 / 0.650 | 0.650 / 0.567 | 0.988 (= max possible, 43 swaps) | 0.947 |

tau(Pr;Re) = 0.2833 (upstream ties) / 0.2167 (half-count ties).

## Next 3 steps
1. E002: Monte Carlo reproduction of Table 1 rows (uniform over all performances: tau(Pr;Re) = 1/3,
   F1 optimal; fixed priors: tau(Pr;Re) = 1/2, Eq. 19, psi* ~ 0.61585, Eq. 20), with all 4 baselines,
   fixed seeds.
2. E003: implement and test the tie-aware weighted-median version of Eq. 12 (IDEAS I1) against a
   brute-force Fréchet scan on many tied random sets (e.g. confusion matrices from small test sets).
3. Find more real leaderboards with confusion matrices (CDnet 2014 per-video results from
   changedetection.net, other grand-challenge leaderboards) and run `compare_baselines` on them.
