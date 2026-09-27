# Lab log (newest entry at the TOP)

Written by Claude Code (research engineer). The research assistant writes in `RESEARCH.md`.
Notebooks are in `notebooks/` and are saved with their outputs, so every number below can be read there.

---

## 2026-09-27 12:35 Restructure to notebooks; walkthrough of the paper (01) and the ties problem (02)

- **What I did**
  - Replaced the old engineering layout with a simple one. All math is now in `notebooks/btp_utils.py`
    (same logic as before, commented with paper equations). The old `src/`, `tests/`, `experiments/`,
    `results/` and old lab files are in `archive/` (not tracked by git; still in git history at commit `454be73`).
  - `01_understand_the_paper.ipynb`: a beginner walkthrough on CADA-RRE. (a) data table, (b) rankings by
    Pr / Re / F1 side by side, (c) Kendall tau with a toy example and the geodesic check (Eq. 6/7),
    (d) swap points (Eq. 11) and a plot of ranks vs b, (e) Fréchet variance (Eq. 8) and Eq. 12,
    (f) the O table for F1 / SIVF / Eq. 22 / Eq. 12 plus a Fig. 8-style bar chart, (g) assert cells,
    (h) summary. It uses upstream's preprocessing (duplicate removal 29 -> 16, epsilon tie-breaking),
    so it reproduces upstream exactly.
  - `02_ties_problem.ipynb`: keeps the ties (half-count convention) and uses **exact fractions** from
    the integer counts, because floating point hides ties. Sections 1-2: tie census and upstream's epsilon
    trick; 3: geodesic check with ties; 4: Eq. 12 on tied data; 5: exact brute-force minimum + plot;
    6: why Eq. 12 misses + a weighted-median conjecture; 7: the four-baseline table under both conventions;
    8: open questions.
  - Correction to the previous session: the CADA-RRE file has **29** entries, not 27 (16 after dedup).

- **Key numbers** (CADA-RRE, 16 methods, 120 pairs)

  Notebook 01 (upstream epsilon ties). All asserts pass: beta* = 0.4264, 44 rankings, tau(Pr;Re) = 0.2833.

  | method | beta | tau(Pr;F) | tau(F;Re) | O |
  |---|---|---|---|---|
  | F1 | 1.000 | 0.367 | 0.917 | 0.616 |
  | SIVF | 1.314 | 0.300 | 0.983 | 0.523 |
  | Heuristic Eq. 22 | 0.789 | 0.433 | 0.850 | 0.709 |
  | Optimal Eq. 12 | 0.426 | 0.633 | 0.650 | 0.988 (= 1 - 1/86, the max with 43 swaps) |

  Notebook 02 (ties kept, half-count, exact). 8 tied pairs (1 in Pr only: M5-M14; 7 in Re only),
  47 disagreeing pairs (vs 43 upstream), tau(Pr;Re) = 0.217.

  | method | beta | tau(Pr;F) | tau(F;Re) | disagree Pr / Re | O (ties kept) | O (upstream eps) |
  |---|---|---|---|---|---|---|
  | F1 | 1.000 | 0.358 | 0.858 | 38.5 / 8.5 | 0.681 | 0.616 |
  | SIVF | 1.314 | 0.292 | 0.925 | 42.5 / 4.5 | 0.596 | 0.523 |
  | Heuristic Eq. 22 | 0.789 | 0.425 | 0.792 | 34.5 / 12.5 | 0.766 | 0.709 |
  | Optimal Eq. 12 (b = 0.154) | 0.426 | 0.650 | 0.567 | 21 / 26 | 0.947 | 0.988 |
  | True optimum, brute force (b = 0.175, beta^2 = 7/33) | 0.461 | 0.608 | 0.608 | 23.5 / 23.5 | 1.000 | n/a |

- **What it means**
  - Reproduction is solid: our notebook matches every upstream number, and the geodesic property holds.
  - F1 is far from the middle on CADA-RRE (it almost copies recall). SIVF is even worse. The Eq. 22
    heuristic is in between. The ranking of the four baselines is the same under both tie conventions.
  - **With ties kept, Eq. 12 is not the optimum.** It lands at b = 0.154 (21 vs 26); the exact minimum of
    Eq. 8 is at b = 0.175 (beta^2 = 7/33).
  - **Correction to the brief's "23 vs 24".** At b = 0.175 two pairs swap at the same time. In exact
    arithmetic, both pairs are tied there, and the split is **23.5 vs 23.5** (O = 1). A float computation
    breaks one of the two ties by rounding, and reports 23 vs 24. On the open intervals on either side, the
    best is 22.5 vs 24.5 (O = 0.979). Exact fractions are needed for any tie analysis.
  - Also caught by exact arithmetic: F1 gives exactly 2/3 to M6, M13 and M15 (a three-way tie). This moves
    F1's O (ties kept) to 0.681, not the 0.691 in the previous session's float computation.
  - **Knife edge in upstream's 0.988.** With ties kept, Eq. 12 lands exactly on beta^2 = 2/11, where three
    pairs (M7-M12, M7-M15, M12-M15) swap at once. On upstream's epsilon data, evaluating at float(2/11) gives
    O = 0.965, and at upstream's own float median (differs in the 15th digit) gives O = 0.988. So the reported
    0.988 depends on rounding.
  - A weighted-median version of Eq. 12 (weight 1 per real swap, 1/2 per Pr-tie at theta = 0, 1/2 per Re-tie
    at theta = infinity) lands exactly on the brute-force optimum here. That is one data set: a conjecture,
    not a result.
  - Not done: no new data sets yet; the PCA manifold plot (paper Fig. 3b) is not in the notebooks.

- **Questions for the research assistant**
  1. Which Kendall tie convention is standard and defensible for ranking classifiers: half-count (tau-a with
     1/2), tau-b, or upstream's epsilon tie-breaking? Literature on distances between rankings with ties
     (e.g. Fagin, Kumar, Mahdian, Sivakumar, Vee 2004). Does the paper's supplementary material say anything?
  2. Prove or refute the weighted-median fix (notebook 02, Section 6) in general. Cover pairs tied in both
     scores and several pairs swapping at the same theta.
  3. Is a ranking with ties in F_beta an acceptable "optimal" answer? The perfect 23.5/23.5 balance exists
     only exactly at a swap point. If a leaderboard must be strictly ordered, how should the optimum be defined?
  4. Parity limit: with S swaps and no ties, is max O = 1 - 1/(2S) for odd S (and 1 for even S)? Table 1
     of the paper says "O = 100%" for Eq. 12. Is that only asymptotic?
  5. Where can per-method confusion matrices for CDnet 2014 (the paper's 53-video study) be downloaded?
     And which other public leaderboards publish full confusion matrices? We need more data sets to see
     whether the ties problem matters beyond small challenges like CADA-RRE.
