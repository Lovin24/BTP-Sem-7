# run_real.py
# Checks on the real leaderboards (no timing here, see run_timings.py):
#   - size of the leaderboard, ties, number of conflicting pairs K
#   - our binary search against the closed form: same ranking?
#   - where F1 is, between the precision ranking and the recall ranking
#   - the lambda-rankings (0.25 and 0.75) against a direct computation
#   - what happens when the precision eps of the search changes
#
#   python run_real.py                 all the leaderboards that are not done yet
#   python run_real.py CADA-RRE MOT17  only these ones
# One json file per leaderboard is written in ../results/real/

import json
import math
import os
import sys
import numpy as np
import leaderboards
from methods import (prepare, crossing_points, count_inversions, binary_search_numpy, ranking,
                     disagreements, beta_from_w)

OUT = os.path.join(leaderboards.RESULTS, "real")
MAX_K = 300_000_000        # above this the crossing points do not fit in the memory of our machine


def tied_pairs(x):
    # number of pairs of methods with exactly the same value
    counts = np.unique(x, return_counts=True)[1]
    return int((counts * (counts - 1) // 2).sum())


def reference(t, k, K):
    # t: all the crossing points. returns a weight just after the k-th smallest crossing point
    # (the middle between it and the next different crossing point), and the number of crossing
    # points that are below this weight. t is reordered in place (no copy, t can be 2 GB)
    if k == 0:
        return float(t.min()) / 2, 0
    t.partition(k - 1)
    tk = float(t[k - 1])
    nxt, above = 1.0, 0
    for start in range(k, K, 10_000_000):          # crossing points after the k-th, by chunks
        part = t[start:start + 10_000_000]
        bigger = part[part > tk + 1e-12]           # closer than 1e-12 is taken as equal
        above += len(bigger)
        if len(bigger):
            nxt = min(nxt, float(bigger.min()))
    return (tk + nxt) / 2, K - above


def run(name):
    p, r = leaderboards.load(name)
    res = {"name": name, "entries": len(p), "entries_with_tp": int(((p > 0) & (r > 0)).sum())}
    u, v = prepare(p, r)
    n = len(u)
    res["n"] = n
    res["pairs"] = n * (n - 1) // 2
    res["pairs_tied_in_precision"] = tied_pairs(u)
    res["pairs_tied_in_recall"] = tied_pairs(v)
    if n < 2:
        return res
    order_p = np.arange(n)
    order_r = np.argsort(v, kind="stable")

    # our method
    w, K, c = binary_search_numpy(u, v, info=True)
    res["K"] = K
    if K == 0:
        return res
    order_ours = ranking(u, v, w)
    res["ours"] = {"w": w, "beta": beta_from_w(w), "C": c, "target": math.ceil(K / 2)}

    # F1 (w = 1/2) and the balanced ranking, as distances to the precision and recall rankings
    c1 = disagreements(order_p, ranking(u, v, 0.5))
    res["f1"] = {"to_precision": c1, "to_recall": K - c1}
    res["precision_recall_kendall_tau"] = 1 - 2 * K / res["pairs"]

    # precision eps of the search (1e-6 takes 20 steps, 1e-9 takes 30, 1e-12 takes 40, 1e-15 takes 50)
    res["eps"] = {}
    for eps in [1e-6, 1e-9, 1e-12, 1e-15]:
        we, _, ce = binary_search_numpy(u, v, eps=eps, info=True)
        res["eps"]["%g" % eps] = {"w": we, "C": ce}

    # the lambda-rankings found by the binary search
    lam_ours = {}
    for lam in [0.25, 0.75]:
        wl, _, cl = binary_search_numpy(u, v, lam=lam, info=True)
        lam_ours[lam] = (wl, cl)
        res["lambda_%.2f" % lam] = {"w": wl, "C": cl, "target": math.ceil(lam * K)}

    # closed form and direct computation from the crossing points
    res["closed_form_run"] = bool(K <= MAX_K)
    if K <= MAX_K:
        t = crossing_points(u, v)
        t.partition([(K - 1) // 2, K // 2])          # median in place, np.median would copy t
        w_cf = float(t[(K - 1) // 2] + t[K // 2]) / 2
        res["closed_form"] = {"w": w_cf, "beta": beta_from_w(w_cf)}
        w_ref, c_ref = reference(t, math.ceil(K / 2), K)
        res["closed_form"]["C_just_after_median"] = c_ref
        res["closed_form"]["pairs_ordered_differently_from_ours"] = disagreements(ranking(u, v, w_ref), order_ours)
        for lam in [0.25, 0.75]:
            w_ref, c_ref = reference(t, math.ceil(lam * K), K)
            res["lambda_%.2f" % lam]["C_direct"] = c_ref
            res["lambda_%.2f" % lam]["pairs_ordered_differently_from_direct"] = disagreements(
                ranking(u, v, w_ref), ranking(u, v, lam_ours[lam][0]))
    return res


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    todo = sys.argv[1:] or leaderboards.names()
    for name in todo:
        path = os.path.join(OUT, name + ".json")
        if os.path.exists(path) and not sys.argv[1:]:
            continue
        res = run(name)
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
        print(name, "n =", res["n"], "K =", res.get("K"), res.get("ours", {}).get("beta"),
              res.get("closed_form", {}).get("pairs_ordered_differently_from_ours"), flush=True)
