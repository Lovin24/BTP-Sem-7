# BTP: optimal ranking score between precision and recall

Final-year thesis (BTP) built on: S. Piérard, A. Deliège, M. Van Droogenbroeck, "What Is the Optimal
Ranking Score Between Precision and Recall? We Can Always Find It and It Is Rarely F1", CVPR 2026
(PDF: `our_work/paper.pdf`). Claude Code is the **research engineer**. A separate Claude chat is the user's
**research assistant** (RA). It cannot see the terminal and only reads files in this folder.

**Priority: the user's understanding matters more than software engineering.** Keep things simple,
explained, and in notebooks.

## Layout (two folders, nothing else)

```
authors_code/   the authors' GitHub repo, exactly as cloned (NEVER edit)
                github.com/pierard/cvpr-2026-optimal-tradeoff-precision-recall
                  code_for_finite_sets_of_performances.ipynb   their notebook
                  data/CADA-RRE.json                           the only dataset they ship
our_work/       everything we write
  paper.pdf                       the base paper
  btp_utils.py                    ALL math functions in one file; each has a short comment saying
                                  what it does and which paper equation it implements
  01_understand_the_paper.ipynb   beginner walkthrough of the paper on CADA-RRE
  02_ties_problem.ipynb           what happens when ties in Pr/Re are kept
  03_binary_search_beta.ipynb     binary search on beta, a second way to get Eq. 12
  NN_<idea>.ipynb                 one new numbered notebook per new idea
  LOG.md                          session log, newest entry at the TOP (written by Claude Code)
  RESEARCH.md                     written by the research assistant, NEVER edit
  archive/                        old engineering-style files, git-ignored, reference only
CLAUDE.md, requirements.txt       this file and the pinned Python packages
.venv/                            Python 3.12 virtual environment (git-ignored)
```

Environment (Windows): run everything with `.venv/Scripts/python`. The machine's registered
Python 3.9/3.13 installs are broken; 3.12 came from `pymanager install 3.12`. Dependencies are in
`requirements.txt`. Use `PYTHONIOENCODING=utf8` when printing Greek letters to the console.

## Protocol

**Start of a session:** read `our_work/RESEARCH.md` (written by the research assistant) and use its
findings. Never edit it. Also skim the top entry of `our_work/LOG.md`.

**Every new idea = a new numbered notebook** in `our_work/` (`04_...`, `05_...`), in the same
explain-then-code style:
- before EVERY code cell, a markdown cell in simple English: what we are doing, why, and which
  equation/figure of the paper it matches;
- new reusable functions go into `btp_utils.py` (with the same kind of short comment), not into
  new modules;
- if an idea from the user is vague, write your interpretation in a markdown cell at the top of
  the notebook before implementing it.

**Every idea is compared against the four baselines** F1, SIVF, Eq. 22 heuristic and Eq. 12 on
the SAME data, reporting O, tau(Pr;F), tau(F;Re) and beta (see `bu.baseline_betas` and
`bu.compare_methods`). Never claim an improvement without numbers; report null or negative
results just as clearly. Fix random seeds when randomness is involved.

**Notebooks are always saved with outputs**, executed top to bottom:
```
cd our_work
../.venv/Scripts/python -m jupyter nbconvert --to notebook --execute --inplace NN_name.ipynb
```

**End of a session, or when the user says "log it":** add an entry at the TOP of `our_work/LOG.md`:
```
## <YYYY-MM-DD HH:MM> <title>
- What I did (which notebook, which cells)
- Key numbers (small table)
- What it means (honest, including failures)
- Questions for the research assistant
```
Then commit.

## Paper notation (use consistently)

- Pr = precision = F_0, Re = recall = F_inf, F_beta^-1 = (1-b) Pr^-1 + b Re^-1, b = beta^2/(1+beta^2)
- Rankings over a finite set of performances Pi = {P1..Pn} (confusion matrices as probabilities
  PTN, PFP, PFN, PTP); pi_- = PTN + PFP, pi_+ = PFN + PTP
- d_tau = normalized Kendall distance (Eq. 5), tau = 1 - 2 d_tau
- Geodesic property: d_tau(Pr;Re) = d_tau(Pr;F_beta) + d_tau(F_beta;Re) for all beta (Eq. 6)
- Optimal tradeoff F_* minimizes the Frechet variance d_tau^2(Pr;F_beta) + d_tau^2(F_beta;Re) (Eq. 8)
- Swap point: theta(Pi,Pj) = -(PTP_i PFP_j - PTP_j PFP_i) / (PTP_i PFN_j - PTP_j PFN_i) (Eq. 11)
- Closed form: beta_*^2 = median{ theta(Pi,Pj) : i<j, theta >= 0 } (Eq. 12)
- Degree of optimality O = P(check | not-agree) = 1 - P(cross)/(1 - P(agree)) (Eqs. 13-16)
- Baselines: F1, SIVF (= F_beta with beta^2 = pi_-/pi_+), heuristic beta^2 = E[PFP]/E[PFN] (Eq. 22)

## Conventions and pitfalls (learned so far)

- **Ties.** `bu.pair_disagreements` counts a pair tied by exactly one score as 1/2 (half-count).
  Upstream instead breaks ties with an epsilon mix of Pr and Re, which makes tied pairs "agree".
  The two conventions give different O values (notebook 02). Always say which one is used.
- **Floating point hides ties.** For anything tie-sensitive, use the exact `*_exact` functions
  (Fractions from integer counts) plus `bu.exact_levels`.
- To reproduce upstream numbers: `remove_duplicates` + `break_ties_like_upstream` + float functions
  (notebook 01).
- SIVF with non-fixed priors uses the mean prior (flag it when priors differ, `bu.priors_are_fixed`).
