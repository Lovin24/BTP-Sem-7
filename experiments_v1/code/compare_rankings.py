# For every leaderboard of the timing benchmark, compares the ranking given by the authors' beta (and by the
# vectorized closed form) with the ranking given by our beta: number of pairs put in opposite order.
import json, warnings
import numpy as np
import fastopt as fo
import utils as u
from case_studies import strictly_opposite
warnings.filterwarnings("ignore")

J = json.load(open("../data/bench_local.json"))
beta = {}
for r in J["rows"]:
    if "beta_sq" in r:
        beta.setdefault(r["n"], {})[r["method"]] = r["beta_sq"]
out = []
for n in sorted(beta):
    rng = np.random.default_rng(1000 + n)                 # same leaderboard as in bench2.py
    pr, re = fo.random_leaderboard(n, rng)
    p, r, _ = u.clean(pr, re)
    g_ours = 1 / fo.f_beta_sq(p, r, beta[n]["ours_vec"])
    row = dict(n=n, m=fo.inversions(-p, -r))
    for k in ("authors", "cf_vec", "ours_py"):
        if k in beta[n]:
            row["opp_" + k] = int(strictly_opposite(1 / fo.f_beta_sq(p, r, beta[n][k]), g_ours))
    out.append(row); print(row, flush=True)
J["rank_check"] = out
json.dump(J, open("../data/bench_local.json", "w"), indent=1)
