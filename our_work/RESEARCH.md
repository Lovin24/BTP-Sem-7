# RESEARCH (written by the research assistant only)

<!-- The research engineer (Claude Code) never edits this file after creating this empty placeholder.
     Answer questions from lab/QUESTIONS.md here, citing their IDs (Q1, Q2, ...). -->

---

## R1 (2026-09-27) How to decide whether a new beta is better than the paper's beta

Asked by the user. Use this protocol in every notebook that proposes a new beta.

### 1. Never compare beta values, compare rankings
- Rankings are piecewise constant in beta: they change only at swap points theta (Eq. 11).
  Two different betas inside the same interval between consecutive swap points give the SAME ranking.
- First check: number of pairs ordered differently by F_new and F_paper
  (`bu.num_disagreeing_pairs(f_new, f_paper)`). If it is 0, it is a tie; stop there.
- Plot on the b = beta^2/(1+beta^2) axis, never raw beta. |beta_new - beta_paper| is not a metric.

### 2. The score: degree of optimality O (Eq. 16), written in counts
Among the D pairs where Pr and Re disagree, let A = pairs where F sides with Re, B = pairs where
F sides with Pr (A + B = D, by Eq. 6).

    O = 1 - |A - B| / (2 D)

This is the same number as `bu.degree_of_optimality`. Check on CADA-RRE (upstream ties):
F1 splits 38/5 of D = 43, so O = 1 - 33/86 = 0.616. Eq. 12 splits 21/22, so O = 1 - 1/86 = 0.988.
Higher O is better (equivalent to lower Frechet variance, Eq. 8).
The ceiling is not always 1: with no ties and D odd, max O = 1 - 1/(2D). Report O next to the exact
brute-force optimum of Eq. 8 (notebook 02), not next to 1.

### 3. Decide which game the new beta plays BEFORE running it

| new beta is ... | opponent | ceiling | what counts as a win |
|---|---|---|---|
| A. another way to hit the equal split on the same data (e.g. weighted median for ties) | Eq. 12 | exact brute-force min of Eq. 8 | O_new > O_Eq12 on some datasets and never below. Only possible where Eq. 12 is not exact: ties, simultaneous swaps, float knife edges |
| B. a cheap predictor that needs no pairwise theta (summary stats, priors, learned) | Eq. 22 heuristic | Eq. 12 | higher O than Eq. 22; also report gap closed = (O_new - O_h) / (O_Eq12 - O_h) |
| C. optimal for a DIFFERENT criterion (e.g. top-weighted Kendall) | Eq. 12, scored on both criteria | n/a | 2x2 table (both betas under both criteria) + one neutral check (top-1 / top-k agreement). Never claim "better" from the new criterion alone: each beta wins its own game by construction |

### 4. Out-of-sample test (the fair test where Eq. 12 can genuinely lose)
Eq. 12 is fitted and scored on the same leaderboard (in-sample). Add at least one of:
- Leave-methods-out: fit beta on a random 70% of methods, score O on the full leaderboard and on the
  pairs involving held-out methods. 200 repeats, fixed seed. Report mean and 5th percentile of O.
- Bootstrap the test samples (only meaningful for small test sets like CADA-RRE; CDnet has millions of
  pixels): resample each method's confusion matrix (multinomial on its counts), recompute. Report the
  spread of beta* and the mean O of a beta fixed on the original data. This treats methods as
  independent, which is an approximation (they share one test set); say so.
A smoother or regularized beta may beat Eq. 12 here, because the median of theta can jump when one
method is added or removed. Run it for the four baselines too.

### 5. Many datasets, stated tie convention, paired test
- One leaderboard (CADA-RRE, 16 methods) cannot support a claim. Target CDnet 2014 (53 videos) plus
  any other public leaderboard with full confusion matrices (see LOG question 5).
- Per method: mean O, worst O, number of datasets at the ceiling, win/tie/loss vs Eq. 12 and vs Eq. 22.
- Significance: paired Wilcoxon signed-rank test on per-dataset O (`scipy.stats.wilcoxon`).
  Zero differences will be common; use `zero_method="zsplit"` or report them separately.
- Always state the tie convention (half-count or upstream epsilon) and use exact fractions for anything
  tie-sensitive.
- Paper reference numbers (CDnet, 53 sets, mean O, Table 1): F1 78.44%, SIVF 56.71%, Eq. 22 89.53%,
  Eq. 12 100%.
