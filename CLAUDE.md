# BTP: optimal ranking score between precision and recall

Final-year thesis (BTP) built on: S. Piérard, A. Deliège, M. Van Droogenbroeck, "What Is the Optimal
Ranking Score Between Precision and Recall? We Can Always Find It and It Is Rarely F1", CVPR 2026
(`paper/`). Claude Code acts as the **research engineer**. A separate Claude chat is the **research
assistant** (RA): it does literature research, math and thesis writing, it CANNOT see the terminal and
only reads files in this folder. So everything done here must be recorded in files (see `lab/`).

## Session protocol (mandatory)

At the START of every session read, in order:
1. `CLAUDE.md` (this file)
2. `lab/STATUS.md`
3. `lab/RESEARCH.md` (written by the RA; use its findings)
4. `lab/QUESTIONS.md` (look for newly answered items)

At the END of every session, or when the user says "log it":
1. OVERWRITE `lab/STATUS.md` (sections: Current goal | What works | What is broken |
   Latest key numbers (table) | Next 3 steps).
2. PREPEND a new entry to `lab/NOTEBOOK.md` (append-only, newest at the TOP) using this template:
   ```
   ### <YYYY-MM-DD HH:MM> <title>
   - Goal:
   - Changes: files created/edited, with a one-line purpose each
   - Commands run: exact commands to reproduce
   - Results: exact numbers (tables), path to results/ folder, figure paths
   - Interpretation: what it means, honestly (include failures and null results)
   - Commit: git hash
   - For the research assistant: questions to research, proofs to check, papers to find, claims to verify
   ```
3. Update `lab/QUESTIONS.md` (IDs Q1, Q2, ...; status open/answered; self-contained context).
4. Update `lab/IDEAS.md` (status untested / running / worked / failed, with a link to the notebook entry).
5. Commit with a clear message. Code + results first, then the log files that cite that commit hash.

## Folder layout

```
paper/        the base paper PDF
upstream/     git clone of github.com/pierard/cvpr-2026-optimal-tradeoff-precision-recall
              (READ-ONLY reference, git-ignored, never edit)
src/btp/      our reusable Python package (pip install -e .)
  metrics.py      Pr, Re, F_beta, priors, beta^2 <-> b
  kendall.py      normalized Kendall distance d_tau (Eq. 5) and tau, with explicit tie convention
  optimal.py      swap points theta (Eq. 11), beta_*^2 (Eq. 12), baselines F1 / SIVF / Eq. 22
  optimality.py   degree of optimality O (Eqs. 13-16); compare_baselines() = the standard table
  preprocess.py   ports of upstream duplicate removal and epsilon tie resolution
  io.py           load upstream-format leaderboard JSON
  runs.py         new_run(name, config) -> results/<YYYY-MM-DD>_<name>/ with config.json
tests/        pytest checks of the paper's identities (Eq. 6 geodesic, Eq. 11, Eq. 12, O)
experiments/  one script per experiment: eNNN_<short_name>.py
results/      one subfolder per run: results/<YYYY-MM-DD>_<short-name>/
lab/          handoff files for the RA (STATUS, NOTEBOOK, QUESTIONS, RESEARCH, IDEAS)
```

Environment: Windows, Python 3.12 venv in `.venv/` (the machine's registered 3.9/3.13 installs are
broken; 3.12 came from `pymanager install 3.12`). Run everything as `.venv/Scripts/python ...`.
Set `PYTHONIOENCODING=utf8` when printing Greek letters. Tests: `.venv/Scripts/python -m pytest -q`.

## Paper notation (use consistently in code and logs)

- Pr = precision = F_0, Re = recall = F_inf, F_beta^-1 = (1-b) Pr^-1 + b Re^-1, b = beta^2/(1+beta^2)
  (equivalently F_beta = PTP / (PTP + (1-b) PFP + b PFN))
- Rankings over a finite set of performances Pi = {P1..Pn} (confusion matrices as probabilities
  PTN, PFP, PFN, PTP); pi_- = PTN+PFP, pi_+ = PFN+PTP
- d_tau = normalized Kendall distance (Eq. 5), tau = 1 - 2 d_tau
- Geodesic property: d_tau(Pr;Re) = d_tau(Pr;F_beta) + d_tau(F_beta;Re) for all beta (Eq. 6);
  in tau form 1 + tau(Pr;Re) = tau(Pr;F_beta) + tau(F_beta;Re) (Eq. 7)
- Optimal tradeoff F_* minimizes the Frechet variance d_tau^2(Pr;F_beta) + d_tau^2(F_beta;Re) (Eq. 8)
- Swap point: theta(Pi,Pj) = -(PTP_i PFP_j - PTP_j PFP_i) / (PTP_i PFN_j - PTP_j PFN_i) (Eq. 11)
- Closed form: beta_*^2 = median{ theta(Pi,Pj) : i<j, theta >= 0 } (Eq. 12)
- Degree of optimality O = P(check | not-agree) = 1 - P(cross)/(1 - P(agree)) (Eqs. 13-16), with
  P(agree) = (tau(Pr;F)+tau(F;Re))/2, P(cross) = |tau(Pr;F)-tau(F;Re)|/4
- Baselines: F1, SIVF (= F_beta with beta^2 = pi_-/pi_+), heuristic beta^2 = E[PFP]/E[PFN] (Eq. 22)

Conventions of ours (documented, flagged for the RA):
- Kendall tie convention in `btp.kendall`: strictly opposite pair = 1, pair tied by exactly one
  score = 1/2, else 0. Upstream instead perturbs Pr/Re by epsilon and uses scipy tau-b. The two
  give different numbers on tied data (see NOTEBOOK 2026-09-27, Q2).
- SIVF with non-fixed priors: we use the mean prior and flag `priors_fixed=False` in outputs.
- Pr with PTP = PFP = 0 is set to 0 (as upstream).

## Rules

- Every new method is compared against ALL baselines (F1, SIVF, Eq. 22 heuristic, Eq. 12 optimum)
  on the SAME sets of performances, reporting O, tau(Pr;F), tau(F;Re), and beta.
  Use `btp.optimality.compare_baselines(ptn, pfp, pfn, ptp, extra={name: beta_sq})`.
- Fix random seeds, and save config + raw outputs (JSON/CSV) + figures (PNG) in results/<run>/
  (use `btp.runs.new_run`).
- Never claim an improvement without numbers. Report null or negative results just as clearly.
- Never edit `upstream/` or `lab/RESEARCH.md`.
- If an idea from the user is vague, write the interpretation in the NOTEBOOK entry before
  implementing it, so the RA can check it.
