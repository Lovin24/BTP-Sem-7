# Experiments v1 (October 2026 round, kept for reference)

Earlier round of experiments for the first draft of the paper (CDnet 2014, synthetic case studies, benchmark timings). The final draft and its experiments are in `../paper/` and `../experiments/`. Paths inside the scripts assume the folders `code/`, `data/`, `cdnet/` stay side by side; `figures/` and the draft files (`main.tex`, zips) are not kept.

Original notes:


## Code (`code/`), run from inside `code/`
- `authors_impl.py`: the authors' notebook functions, unchanged except for removed prints.
- `fastopt.py`: NumPy closed form and our binary search.
- `bench2.py one <authors|cf_vec|ours_py|ours_vec> <n>`: time + peak memory in a fresh process.
- `compare_rankings.py`: checks that all programs give the same ranking on the benchmark leaderboards.
- `cdnet_experiment.py`: CDnet 2014, all 53 videos, authors' code vs ours.
- `case_studies.py P1 P2 P3_0.1 P3_0.5 P4_0.1 P4_0.5 P5_0.1 P5_0.5`: synthetic case studies.
- `experiments.py cada | random_D1 | random_D3 | random_D4 | random_D5 | D3 | D4 | D5 | big`.

## Data (`data/`), used in the paper
`bench_local.json`, `cdnet_results.json`, `case_studies.json`, `experiments_local.json`
(all measured on the Intel Core i5-13500HX laptop, Ubuntu 22.04.5 VM, 2 vCPUs, 3.8 GiB RAM).
`cdnet/raw/*.csv`: confusion matrices of the 56 methods on the 53 CDnet 2014 videos (changedetection.net, Oct 2026).
Older files `bench.json`, `experiments.json`, `bench_local.jsonl`, `bench_local.log` are NOT used in the paper.
