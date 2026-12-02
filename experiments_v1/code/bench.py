# Running-time and memory benchmark: closed form (Eqs. 11-12) vs bisection.
import json, time, sys, tracemalloc, warnings
import numpy as np
import fastopt as fo
import utils as u
warnings.filterwarnings("ignore")

def best(f, runs):
    t_best, out = np.inf, None
    for _ in range(runs):
        t = time.perf_counter(); out = f(); t = time.perf_counter() - t
        t_best = min(t_best, t)
    return t_best, out

def peak(f):
    tracemalloc.start(); tracemalloc.reset_peak()
    f(); p = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    return p

def py_counter(s):
    # the pure-Python merge sort of our first implementation (utils.count_inversions)
    return u.count_inversions(-np.arange(len(s), dtype=float), -s.astype(float))

rng = np.random.default_rng(0)
sizes = [16, 100, 300, 1000, 3000, 10000, 30000, 100000, 300000, 1000000]
rows = []
for n in sizes:
    pr, re = fo.random_leaderboard(n, rng)
    runs = 5 if n <= 3000 else (3 if n <= 30000 else 1)
    row = dict(n=n)
    t, (bsq, info) = best(lambda: fo.bisection(pr, re, return_info=True), runs)
    row.update(ours_vec=t, bsq_ours=bsq, m=info["m"], steps=info["steps"], A=info["A"])
    if n <= 100000:
        row["ours_py"], _ = best(lambda: fo.bisection(pr, re, counter=py_counter), 1)
    if n <= 3000:
        row["paper_loop"], _ = best(lambda: fo.closed_form(pr, re, swap=fo.swap_points_loop), min(runs, 3))
    if n <= 30000:
        row["paper_numpy"], row["bsq_paper"] = best(lambda: fo.closed_form(pr, re), runs)
        row["mem_paper"] = peak(lambda: fo.closed_form(pr, re))
    row["mem_ours"] = peak(lambda: fo.bisection(pr, re)) if n <= 300000 else None
    rows.append(row); print(row, flush=True)
    json.dump(rows, open("../data/bench.json", "w"), indent=1)
