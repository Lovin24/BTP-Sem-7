# BTP: Optimal ranking score between precision and recall

Base paper: S. Pierard, A. Deliege, M. Van Droogenbroeck, "What Is the Optimal Ranking Score Between
Precision and Recall? We Can Always Find It and It Is Rarely F1", CVPR 2026.

## Folders

- `authors_code/` : the authors' code from GitHub (github.com/pierard/cvpr-2026-optimal-tradeoff-precision-recall), not modified
- `our_work/` : our work
  - `paper.pdf` : the base paper
  - `utils.py` : small helper functions (loading data, F-beta, Kendall distance, swap points, degree of optimality)
  - `01_reproduce_paper.ipynb` : reproducing the paper's results on the CADA-RRE leaderboard
  - `02_ties.ipynb` : what happens if ties in precision / recall are kept
  - `03_binary_search.ipynb` : our method, finding the optimal beta with binary search

## Running

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
cd our_work
..\.venv\Scripts\python -m jupyter lab
```
