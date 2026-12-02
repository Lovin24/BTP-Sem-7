# check_synthetic.py
# Correctness of the binary search on random leaderboards: 100 leaderboards of each kind, with a
# random number of methods between 3 and 3000. For lambda = 0.25, 0.5 and 0.75 the ranking found by
# the binary search is compared with the ranking obtained directly from the crossing points.
# Result: ../results/synthetic_check.csv

import csv
import math
import os
import numpy as np
import leaderboards
import synthetic
from methods import prepare, crossing_points, binary_search_numpy, ranking, disagreements
from run_real import reference

rng = np.random.default_rng(2026)
rows = []
for kind in synthetic.KINDS:
    for i in range(100):
        n = int(rng.integers(3, 3001))
        p, r = synthetic.make(kind, n, seed=1000 + i)
        u, v = prepare(p, r)
        t = crossing_points(u, v)
        K = len(t)
        if K == 0:
            continue
        row = [kind, len(u), K]
        for lam in [0.25, 0.5, 0.75]:
            w, _, c = binary_search_numpy(u, v, lam=lam, info=True)
            w_ref, c_ref = reference(t, math.ceil(lam * K), K)
            row += [c, math.ceil(lam * K), disagreements(ranking(u, v, w), ranking(u, v, w_ref))]
        rows.append(row)
    print(kind, "done", flush=True)

with open(os.path.join(leaderboards.RESULTS, "synthetic_check.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["kind", "n", "K", "C_025", "target_025", "diff_025", "C_050", "target_050", "diff_050",
                "C_075", "target_075", "diff_075"])
    w.writerows(rows)
bad = sum(1 for x in rows if x[5] or x[8] or x[11] or x[3] != x[4] or x[6] != x[7] or x[9] != x[10])
print(len(rows), "leaderboards,", bad, "with a difference")
