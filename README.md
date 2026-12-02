# BTP Sem 7: Optimal ranking score between precision and recall

Base paper: S. Pierard, A. Deliege, M. Van Droogenbroeck, "What Is the Optimal Ranking Score Between
Precision and Recall? We Can Always Find It and It Is Rarely F1", CVPR 2026
(`references/pierard2026_cvpr_optimal_ranking.pdf`).

Our contribution: a binary search on beta that finds the same optimal F-beta ranking as the paper's closed
form, with a quasi-linear running time, tested on real leaderboards (CADA-RRE, MOTChallenge, OpenML).

## Layout

| Folder | What is in it |
|---|---|
| `paper/` | Final draft: `main.tex`, `main.pdf`, `figures/`. `saved_for_later/` holds sections and figures cut from earlier drafts |
| `experiments/` | Experiments of the final draft: `code/`, `data/` (raw and leaderboards), `results/`. Has its own `README.md` and `requirements.txt` |
| `experiments_v1/` | Earlier October round (CDnet 2014, case studies, first timings), kept for reference |
| `notebooks/` | First-phase notebooks: `01_reproduce_paper`, `02_ties`, `03_binary_search`, `04_timing`, plus `utils.py` |
| `report/` | Semester report (`BTP_Report.pdf`, LaTeX source in `latex/`) and the presentation (`.pdf`, `.pptx`) |
| `references/` | The base paper |
| `authors_code/` | Not in git. Clone of the authors' code, see below |

## Setup

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
git clone https://github.com/pierard/cvpr-2026-optimal-tradeoff-precision-recall authors_code
cd notebooks
..\.venv\Scripts\python -m jupyter lab
```

The notebooks read `../authors_code/data/CADA-RRE.json`, so the authors' repo has to be cloned next to them.

## Experiments of the paper

See `experiments/README.md`. Scripts run from inside `experiments/code/`; figures are written to
`paper/figures/`. Compile the paper with `pdflatex main.tex` (twice) inside `paper/`.
