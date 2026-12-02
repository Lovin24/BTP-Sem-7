# Experiments

Code and results of the Experiments section of the paper. No model is trained: every leaderboard is made of
results that were already published by someone else.

## Folders

- `code/` : the scripts (listed below)
- `data/raw/` : the downloaded files, as they were downloaded (accessed 11 Nov 2026)
- `data/leaderboards/` : one csv per leaderboard (id, tp, fp, fn), made by `leaderboards.py`
- `results/` : everything that is measured. The paper only uses numbers from this folder.
- the figures are written to `../paper/figures/` (the figures folder of the paper)

## Data

| Leaderboard | Source | Entries | n |
|---|---|---|---|
| CADA-RRE | github.com/pierard/cvpr-2026-optimal-tradeoff-precision-recall (data/CADA-RRE.json) | 29 | 15 |
| MOT15, MOT16, MOT17, MOT20 | motchallenge.net/results/ (archived results, state of 16 April 2026) | 110 to 219 | 110 to 218 |
| OpenML tasks 7592, 3904, 14965, 9977, 3954, 219 (adult, jm1, bank-marketing, nomao, MagicTelescope, electricity) | openml.org, all stored runs (precision and recall per class) | 9,452 to 73,945 | 8,375 to 44,361 |

n is the number of methods after removing the methods without any true positive and merging the methods with
the same precision and recall.

- MOTChallenge: TP = (number of ground-truth boxes) - FN. It gives back the published Rcll and Prcn of every entry.
- OpenML: the positive class is the minority class. TP and TN come from the recall of each class, and every run
  gives back its stored precision.
- CDnet 2014 (changedetection.net) is not used: the site could not be reached when the data was collected.

## Scripts (run them from inside `code/`, in this order)

| Script | What it does |
|---|---|
| `download_data.py` | downloads the published results into `data/raw/` (needs internet, OpenML takes 30 to 60 minutes) |
| `leaderboards.py` | builds `data/leaderboards/*.csv` and `results/leaderboards.csv` |
| `run_real.py` | on every real leaderboard: K, ties, our ranking vs the closed form, F1, lambda-rankings, precision eps from 1e-6 to 1e-15. Writes `results/real/<name>.json` |
| `check_synthetic.py` | 500 random leaderboards, our ranking vs the crossing points for lambda = 0.25, 0.5, 0.75. Writes `results/synthetic_check.csv` |
| `run_timings.py real` and `run_timings.py synthetic` | time and memory of the four programs, one fresh process per measurement (`time_one.py`). Writes `results/timings.csv`. Can be stopped and started again |
| `make_figures.py` | the three figures (`../paper/figures/scaling.pdf`, `speedup.pdf`, `count.pdf`), the rows of Table 2 (`results/table_real.tex`) and `results/summary.json` (fitted slopes, crossover) |

Other files: `methods.py` (closed form and binary search, plain Python and NumPy), `synthetic.py` (the five
kinds of random leaderboards).

## Settings

- Machine: laptop with an Intel Core i5-13500HX, experiments run in an Ubuntu 22.04.5 VM (Hyper-V) with 2
  logical CPUs, 3.8 GiB RAM, no swap, no GPU. Full details in `results/system_info.txt`.
- Python 3.10.12, NumPy 2.2.6, matplotlib 3.10.9 (only for the figures).
- `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` (set by `run_timings.py`).
- Time: `time.perf_counter` around the search only. Memory: peak resident set size (VmHWM) minus the resident
  set size just before the search.
- Best of 5 runs when a run takes less than 2 s, of 3 runs below 20 s, 1 run otherwise.
- Limits: 3 GB of memory (`RLIMIT_AS`), 120 s per run.
- Binary search: precision eps = 1e-12 (the interval is halved until it is not longer than eps, 40 steps).
- Random leaderboards: `numpy.random.default_rng([seed, kind, n])` with seed 0 for the timings,
  seeds 1000 to 1099 and `default_rng(2026)` for the sizes in `check_synthetic.py`.
