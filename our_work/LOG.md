# Lab log (newest entry at the TOP)

Written by Claude Code (research engineer). The research assistant writes in `RESEARCH.md`.
Notebooks are in `our_work/` (this folder) and are saved with their outputs, so every number below can be read there.

---

## 2026-09-28 01:40 Notebook 03 rewritten: simple binary search that returns hi

- **What I did**
  - Rewrote `03_binary_search_beta.ipynb` to be readable in one pass (28 cells instead of 48):
    1 data (CADA-RRE explained), 2 cleaning like the authors, 3 Pr vs Re disagree (m = 43 fights),
    4 paper's method (swap points + median), 5 our method (check "A >= B?", a plain 100-step bisection
    on b in [0, 1] that returns `hi`, a staircase picture), 6 compare b, rankings and O (paper's formula),
    7 500 random leaderboards, 8 asserts, 9 summary.
  - No more snapping to the exact swap point: `hi` itself is the answer. The check uses
    `bu.flips_from_pr_and_re` (strict counts: a pair tied in F counts as still on precision's side), so `hi`
    always lands just after the switching swap point, never on a knife-edge tie.
  - Removed from notebook 03 (still in git history, commit 6b54789): the exact ties-kept search (7/33 vs 2/11),
    the timing section and the eps-tie random family. Functions stay in `btp_utils.py`.

- **Key numbers**

  | | b | beta | A / B | O (paper's formula) |
  |---|---|---|---|---|
  | paper (Eq. 12) | 0.1538461538 | 0.4264 | 22 / 21 | 0.9884 |
  | ours (return hi) | 0.1538461538 | 0.4264 | 22 / 21 | 0.9884 |

  Rankings identical (0 pairs differ). Random (seed 0, 494 tie-free sets): best possible split in 494/494;
  for even m, identical ranking to the paper in 253/253.

- **What it means:** returning `hi` is correct for tie-free data (and for the authors' eps tie-breaking). With
  ties kept and several pairs swapping at exactly the same beta, `hi` can overshoot; that case needs the exact
  version (`bu.optimal_beta_sq_binary_search_exact`).

- **Questions for the research assistant:** none new.

---

## 2026-09-28 00:45 Simplified the folder layout (two folders)

- **What I did**
  - `upstream/` -> `authors_code/` (the authors' GitHub repo, untouched).
  - `notebooks/`, `lab/LOG.md`, `lab/RESEARCH.md`, `paper/*.pdf`, `archive/` -> all inside `our_work/`
    (the PDF is now `our_work/paper.pdf`). Removed the empty `lab/` and `paper/` folders.
  - Updated the data path in notebooks 01, 02, 03 (`../authors_code/data/CADA-RRE.json`) and the file
    references in their markdown; updated `.gitignore` and the layout/commands in `CLAUDE.md`.
  - Checked that all three notebooks still run top to bottom from `our_work/` (pinned versions,
    Python 3.12). Saved outputs were not re-generated: only paths changed, no numbers.

- **Key numbers:** none (no computation changed).

- **Questions for the research assistant**
  1. `RESEARCH.md` now lives in `our_work/RESEARCH.md` (content unchanged). Please write there from now on.

---

## 2026-09-27 17:45 Notebook 03: binary search on beta (a second way to get Eq. 12)

- **What I did**
  - The user's idea: instead of computing every swap point and taking the median (Eqs. 11-12), binary search on
    b = beta^2/(1+beta^2) in [0, 1] with the check "A(b) >= B(b)?", where A = # pairs where F_b disagrees with Pr
    and B = # pairs where F_b disagrees with Re (Kendall counts, Eq. 5). It is monotone because each pair swaps
    once and never swaps back (Eqs. 4-6).
  - `btp_utils.py`, new section 9: `count_inversions` (merge sort, O(n log n)), `positions`, `f_from_b`,
    `ranking_order`, `flips_from_pr_and_re`, `swaps_between`, `binary_search_b`,
    `optimal_beta_sq_binary_search` (two searches, ">=" and ">", each snapped to the exact swap point of the last
    pair left in [lo, hi]; m even -> average of the two, like np.median), and
    `optimal_beta_sq_binary_search_exact` (ties kept, half-count, exact fractions; best of just-before / at /
    just-after the crossing by Eq. 8).
  - `03_binary_search_beta.ipynb`, laid out like the upstream notebook: 1-3 data (upstream cleaning),
    4 Method 1 (Eq. 12), 5 Method 2 (check function, staircase plot of A and B, step-by-step trace),
    6 both betas side by side + rankings, 7 F_beta curves with both answers, 8 four-baseline table + ours,
    9 1000 random leaderboards (seed 0), 10 timing n = 100 to 30000, 11 ties kept (exact), 12 asserts (all pass),
    13 summary.
  - Executed with a Linux Python 3.10 env on the linked machine (this session cannot run the Windows `.venv`).
    Re-run with `.venv/Scripts/python` to refresh the timings on Windows; all other outputs are deterministic.

- **Key numbers**

  CADA-RRE (upstream eps ties, 16 methods, m = 43):

  | method | beta^2 | beta | O | work |
  |---|---|---|---|---|
  | Eq. 12 (paper) | 0.18181818181818374 | 0.4264 | 0.988 | 120 swap points + median |
  | Binary search (ours) | 0.18181818181818374 (bit for bit) | 0.4264 | 0.988 | 2 x 49 checks |

  | test | result |
  |---|---|
  | random family A (no ties), seed 0 | 494/494 bit-identical, mean 15.3 checks |
  | random family B (small integer test sets, eps ties) | 482 identical, 6 equal up to rounding, 4 different |
  | timing n = 10000 | Eq. 12 1.87 s, binary search 1.71 s (pure Python merge sort) |
  | timing n = 30000 | binary search 6.4 s; Eq. 12 skipped (4.5e8 swap points in memory) |
  | ties kept, exact (half-count) | Eq. 12: 2/11, split 21/26, O = 0.947. Binary search: 7/33, split 23.5/23.5, O = 1, in 7 checks |

- **What it means**
  - The binary search is a second, independent characterization of the same optimum. On tie-free data it gives
    exactly Eq. 12's beta (by design, it is not a new beta).
  - Speed does not matter at CADA-RRE / CDnet sizes; the O(n) memory matters only for very large leaderboards.
  - Its real value: it targets the definition (Eqs. 8-9), not the median shortcut. (1) With ties kept it finds the
    exact Eq. 8 minimum of notebook 02 (7/33), where Eq. 12 does not. (2) The 4 "different" random sets all have
    spurious theta = 0 entries in Eq. 12's list: pairs tied in Pr are ordered like Re by the eps trick, but in floats
    1/Pr_i - 1/Pr_j rounds to 0, so upstream's Eq. 11 code still reports a swap at theta = 0 and the median shifts.
    The binary search is not affected (O_binary >= O_eq12 in all 4).
  - Caveat: O evaluated exactly at a swap point is a knife edge (F ties decided by rounding), so two betas equal up
    to rounding can show O values one pair apart.
  - Note: on the linked-machine mount, git cannot delete its lock files without delete permission. A `git status`
    left a stale `.git/index.lock`; it was removed after the user granted permission.

- **Questions for the research assistant**
  1. Is "median of theta = first b where A(b) >= B(b)" worth stating as a lemma in the thesis? Any prior work?
  2. Under the half-count convention, is A(b) always non-decreasing and B(b) non-increasing (needed for the exact
     version)? Is best-of-three always the exact minimum of Eq. 8?
  3. Does the spurious theta = 0 effect of the eps trick change any of the paper's CDnet numbers? (We have no CDnet
     confusion matrices yet.)
  4. For a top-weighted version, the check only needs a weighted inversion count. Which weights?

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
