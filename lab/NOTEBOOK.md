# Lab notebook (append-only, newest entry at the TOP)

Written by the research engineer (Claude Code). Each entry is self-contained. Paths are relative to
the repo root `C:\Users\Lakshay\Desktop\BTP`. Paper equation numbers refer to the CVPR 2026 paper in `paper/`.

---

### 2026-09-27 12:17 Workspace setup + reproduction of the upstream notebook (E001)

- **Goal:** Set up the workspace (Step 1 of the brief), then reproduce the key numbers of the
  upstream notebook `code_for_finite_sets_of_performances.ipynb` (CADA-RRE leaderboard, Fig. 3 of
  the paper) before building anything new.

- **Changes:**
  - `paper/` holds the PDF (moved there). `upstream/` is a read-only clone of
    github.com/pierard/cvpr-2026-optimal-tradeoff-precision-recall at commit `9f0b888`
    (2026-03-30). It is git-ignored. It contains only `README.md`, the notebook and
    `data/CADA-RRE.json` (27 leaderboard entries).
  - `src/btp/metrics.py`: Pr, Re, F_beta (confusion-matrix form, safe when PTP = 0), priors, beta^2 <-> b.
  - `src/btp/kendall.py`: normalized Kendall distance d_tau (Eq. 5) by exact pair counting, with an explicit tie convention.
  - `src/btp/optimal.py`: swap points theta (Eq. 11) in both the confusion-matrix form and upstream's 1/Pr, 1/Re form; beta_*^2 (Eq. 12); baselines F1, SIVF (beta^2 = pi_-/pi_+), Eq. 22 heuristic.
  - `src/btp/optimality.py`: degree of optimality O and P(agree/cross/check) (Eqs. 13-16); `compare_baselines()` builds the standard 4-baseline table.
  - `src/btp/preprocess.py`: faithful ports of upstream's duplicate removal and epsilon tie resolution.
  - `src/btp/io.py`, `src/btp/runs.py`: JSON loader; run-folder helper that writes config.json with the git hash.
  - `tests/test_core.py`: 18 pytest checks: the two F_beta forms agree; our tau equals scipy's without ties; Eq. 6 holds for random Dirichlet sets (also exactly at swap points); len(theta) = number of discordant pairs; Eq. 12 minimizes Eq. 8; limits of O.
  - `experiments/e001_reproduce_upstream.py`: this experiment.
  - `CLAUDE.md`, `requirements.txt`, `pyproject.toml`, `.gitignore`, `lab/*`.
  - Environment: the machine's registered Python 3.9/3.13 installs were broken, so Python 3.12.10 was installed with the official Windows install manager (`pymanager install 3.12`). The venv is in `.venv/`.

- **Commands run:**
  ```
  git clone https://github.com/pierard/cvpr-2026-optimal-tradeoff-precision-recall upstream
  pymanager install 3.12
  pymanager exec -V:3.12 -m venv .venv
  .venv/Scripts/python -m pip install -r requirements.txt
  .venv/Scripts/python -m pytest -q                       # 18 passed
  PYTHONIOENCODING=utf8 .venv/Scripts/python experiments/e001_reproduce_upstream.py
  ```

- **Results** (run folder `results/2026-09-27_e001_reproduce_upstream/`):

  **(A)+(B) Upstream notebook re-executed vs our code on the same preprocessing** (dedup 27 -> 16
  entities, epsilon tie resolution with eps = 1e-15, scipy tau). File: `comparison_upstream_vs_ours.csv`.

  | quantity | upstream notebook (re-executed) | ours | match |
  |---|---|---|---|
  | n after dedup | 16 | 16 | yes |
  | tau(Pr;Re) | 0.283333 | 0.283333 | yes |
  | F1: tau(Pr;F), tau(F;Re) | 0.366667, 0.916667 | 0.366667, 0.916667 | yes |
  | F1: O | 0.616279 | 0.616279 | yes |
  | Eq. 12: b, beta | 0.153846, 0.426401 | 0.153846, 0.426401 | yes |
  | Eq. 12: tau(Pr;F), tau(F;Re) | 0.633333, 0.650000 | 0.633333, 0.650000 | yes |
  | Eq. 12: O | 0.988372 | 0.988372 | yes |
  | # rankings inducible by F_beta | 44 | 44 | yes |
  | F_beta ranks like Pr for beta < | 0.134840 | 0.134840 | yes |
  | F_beta ranks like Re for beta > | 1.507557 | 1.507557 | yes |
  | PCA total explained variance (Fig. 3b) | 0.936572 | not re-implemented | n/a |

  The re-executed outputs are identical to the outputs stored in the upstream notebook (the authors' run).
  Against the paper text: beta = 0.426 (Fig. 3a) matches, 44 rankings matches, "beta >= 1.508 mimics Re"
  matches. **Mismatch:** Fig. 3b caption says PCA explains 93.57% of the variance, but the notebook
  (theirs and ours) gives 93.657%. Probably a typo/transposition in the paper; it does not matter.

  Extra (upstream path): there are S = 43 swap points (all distinct). S is odd, so no F_beta can be
  exactly equidistant. The best achievable O is 1 - 1/(2S) = 0.988372, and Eq. 12 attains it.

  **(C) Our "clean" path**: the same 16 entities, confusion matrices directly, NO epsilon
  perturbation, our half-count tie convention. File: `baselines_clean.csv`.

  | method | beta^2 | beta | tau(Pr;F) | tau(F;Re) | O | P(agree) | P(cross) |
  |---|---|---|---|---|---|---|---|
  | F1 | 1.000 | 1.000 | 0.3667 | 0.8500 | 0.6915 | 0.6083 | 0.1208 |
  | SIVF (pi_+ = 11/30 fixed) | 1.727 | 1.314 | 0.2917 | 0.9250 | 0.5957 | 0.6083 | 0.1583 |
  | Heuristic Eq. 22 | 0.622 | 0.789 | 0.4250 | 0.7917 | 0.7660 | 0.6083 | 0.0917 |
  | Optimal Eq. 12 | 0.182 | 0.426 | 0.6500 | 0.5667 | 0.9468 | 0.6083 | 0.0208 |

  The geodesic residual (1 + tau(Pr;Re)) - (tau(Pr;F) + tau(F;Re)) is 0.0 for all rows.
  Dense scan of the Fréchet variance (Eq. 8) over 4001 values of b (`frechet_scan.csv`):
  the grid minimum is 0.076736 at b = 0.175 (beta^2 ~ 0.212), but Eq. 12 gives 0.077569 at
  b = 0.1538. **So on tied data, Eq. 12 is NOT the exact minimizer under our convention.**
  Figure: `results/2026-09-27_e001_reproduce_upstream/frechet_and_tau_vs_b.png`.

  Tie census of the 16 deduplicated entities (120 pairs): 43 strictly discordant (Pr vs Re),
  1 pair tied in Pr only, 7 pairs tied in Re only. 6 of the 27 raw entries have PTP = 0; they all
  collapse to one (Pr, Re) = (0, 0) entity.

- **Interpretation:**
  - The reproduction succeeds: our independent implementation gives exactly the upstream numbers
    on the upstream preprocessing. The paper's identities (Eq. 6/7, Eq. 11, Eq. 12 minimizing Eq. 8)
    hold in our unit tests on random tie-free sets.
  - Eq. 12 is optimal only up to the integer/parity limit: with an odd number S of swaps, O_max =
    1 - 1/(2S) < 1. Table 1 reports "O = 100%" for the optimum, which is exact only when S is even
    (or asymptotically). Minor, but worth one sentence in the thesis.
  - **Ties change the numbers noticeably.** CADA-RRE has only 30 test cases, so many Pr/Re values
    coincide. Upstream breaks ties by mixing Pr and Re with a tiny epsilon: a pair tied in Pr gets
    ordered by Re (and vice versa), so it becomes a "concordant" pair. Our half-count convention
    instead treats it as half-discordant. The O of F1 then moves from 0.616 to 0.691, and the O of the
    Eq. 12 optimum from 0.988 to 0.947. The reported O depends on the tie convention, and the paper
    does not discuss this. Real leaderboards with small test sets always have ties, so this is a
    possible thesis contribution (see IDEAS I1, Q2).
  - Why Eq. 12 fails under half-counting: a pair tied only in Pr has theta = 0 and adds 1/2 to
    d(Pr;F_beta) for every beta > 0. A pair tied only in Re has an infinite theta; it is excluded from
    Eq. 12 but adds 1/2 to d(F_beta;Re) for every finite beta. Balancing the two distances then needs a
    **weighted** median: weight 1 for each discordant theta, weight 1/2 for each Pr-tie (at 0) and for
    each Re-tie (at +inf). Here that is 43 + 0.5 + 3.5 = 47 half-units, so the optimum moves to the right,
    consistent with the grid minimum at b = 0.175. Not yet implemented or proven (IDEAS I1).
  - The ranking among baselines is the same under both conventions: Eq. 12 > Eq. 22 heuristic > F1 > SIVF.
    On CADA-RRE, F1 and SIVF are both far from optimal, and SIVF is worst (it sits close to Re).

- **Commit:** `f69ceb9` (code + results). This log is committed in the next commit.

- **For the research assistant:**
  1. (Q1) Check the parity claim: for a finite tie-free set with S swap points, the best O over all
     beta is 1 - 1/(2S) if S is odd and 1 if S is even, and Eq. 12 attains it. Is there a cleaner
     statement in the paper's supplementary material?
  2. (Q2) Which tie convention for Kendall's distance is standard and defensible when ranking
     classifiers (tau-a with half-counting, tau-b, epsilon lexicographic tie-breaking as upstream)?
     Does the paper's supplementary material say how ties should be handled? Look for literature on
     Kendall distance between partial rankings / rankings with ties (e.g. Fagin et al. 2004,
     "Comparing and aggregating rankings with ties", and Kemeny with ties).
  3. (Q3) Derive or refute: with ties and the half-count convention, the minimizer of Eq. 8 over beta
     is the weighted median of {theta_ij (weight 1)} ∪ {0 (weight 1/2 per Pr-only tie)} ∪
     {+inf (weight 1/2 per Re-only tie)}. What happens to pairs tied in both, and to exact duplicates?
  4. (Q4) Paper Fig. 3b says 93.57% explained variance; the notebook gives 93.657%. Confirm it is a typo.
