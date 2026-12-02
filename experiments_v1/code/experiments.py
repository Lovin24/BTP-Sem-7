# CADA-RRE numbers, exactness on random leaderboards, lambda-tradeoffs and Monte Carlo estimation.
# Usage: python experiments.py [cada|random|D3|D4|D5|big|all]   (results are merged into ../data/experiments_local.json)
import json, os, sys, time, warnings
import numpy as np
import fastopt as fo
import utils as u
warnings.filterwarnings("ignore")
PART = sys.argv[1] if len(sys.argv) > 1 else "all"
OUT = "../data/experiments_local.json"
out = json.load(open(OUT)) if os.path.exists(OUT) else {}
out.setdefault("mc", {})


def want(p):
    return PART in ("all", p)


def sample(dist, n, rng, pi=None):
    if dist == "D1":
        return fo.random_leaderboard(n, rng)
    if pi is None:
        pi = rng.uniform(0.05, 0.95)
    if dist == "D3":                                     # uniform in ROC
        fpr, tpr = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    elif dist == "D4":                                   # above the no-skill diagonal
        a, b = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
        fpr, tpr = np.minimum(a, b), np.maximum(a, b)
    elif dist == "D5":                                   # close to oracle
        fpr, tpr = rng.uniform(0, pi, n), rng.uniform(pi, 1, n)
    tpp, fpp = pi * tpr, (1 - pi) * fpr
    return tpp / (tpp + fpp), tpr


# ------------------------------------------------------------------ CADA-RRE
if want("cada"):
    ids, tp, fp, fn, tn = u.load_data("../data/CADA-RRE.json")
    pr0, re0 = u.precision_recall(tp, fp, fn, tn)
    pr, re, keep = u.clean(pr0, re0)
    th = u.swap_points(pr, re)
    m = len(th)
    cada = dict(n_raw=len(pr0), n=len(pr), m=m, pairs=len(pr) * (len(pr) - 1) // 2)
    bsq_cf = float(np.median(th))
    bsq_bs, info = fo.bisection(pr, re, return_info=True)
    cada.update(bsq_cf=bsq_cf, bsq_bs=bsq_bs, steps=info["steps"])
    rows = []
    for name, bsq in [("F1", 1.0), ("SIVF", (tn[0] + fp[0]) / (tp[0] + fn[0])),
                      ("Heuristic", fp[keep].sum() / fn[keep].sum()), ("ClosedForm", bsq_cf), ("Bisection", bsq_bs)]:
        f = fo.f_beta_sq(pr, re, bsq)
        O, t1, t2 = u.optimality(pr, re, f)
        rows.append(dict(name=name, beta=float(np.sqrt(bsq)), A=float(u.count_disagreements(pr, f)),
                         B=float(u.count_disagreements(f, re)), tau1=t1, tau2=t2, O=O))
    cada["rows"] = rows
    lam_rows = []
    for lam in [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]:
        bsq = fo.bisection(pr, re, lam=lam)
        f = fo.f_beta_sq(pr, re, bsq)
        rank = (-f).argsort().argsort() + 1
        lam_rows.append(dict(lam=lam, beta=float(np.sqrt(bsq)), A=float(u.count_disagreements(pr, f)),
                             top3=[int(i) for i in np.argsort(-f)[:3]], rank_M12=int(rank[12])))
    cada["lam"] = lam_rows
    out["cada"] = cada
    print(json.dumps(cada))

# ------------------------------------------------------------------ random leaderboards
for dist in ["D1", "D3", "D4", "D5"]:
    if want("random") or PART == "random_" + dist:
        rng = np.random.default_rng({"D1": 11, "D3": 13, "D4": 14, "D5": 15}[dist])
        out.setdefault("random", {})
        c = dict(boards=0, opt_split=0, same_rank_even=0, even=0, quantile_ok=0, quantile_tests=0, max_steps=0)
        for _ in range(250):
            n = int(rng.integers(3, 401))
            p, r = sample(dist, n, rng)
            th = fo.swap_points_numpy(p, r)
            if th.size == 0:
                continue
            c["boards"] += 1
            bsq, info = fo.bisection(p, r, return_info=True)
            c["max_steps"] = max(c["max_steps"], info["steps"])
            assert info["m"] == th.size
            A = fo.inversions(1 / p, 1 / fo.f_beta_sq(p, r, bsq))
            c["opt_split"] += int(A == np.ceil(th.size / 2))
            if th.size % 2 == 0:
                c["even"] += 1
                fm = fo.f_beta_sq(p, r, np.median(th))
                c["same_rank_even"] += int(fo.inversions(1 / fo.f_beta_sq(p, r, bsq), 1 / fm) == 0)
            for lam in [0.1, 0.25, 0.75, 0.9]:
                q = np.sort(th)[int(np.ceil(lam * th.size)) - 1]       # lam-quantile of the swap points
                b2 = fo.bisection(p, r, lam=lam)
                c["quantile_tests"] += 1
                c["quantile_ok"] += int(abs(b2 - q) <= 1e-9 * max(1, q))
        out["random"][dist] = c
        print(dist, c, flush=True)

# ------------------------------------------------------------------ Monte Carlo optimal beta vs prior
for dist in ["D3", "D4", "D5"]:
    if want(dist):
        rng = np.random.default_rng({"D3": 3, "D4": 4, "D5": 5}[dist])
        res = []
        for pi in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
            p, r = sample(dist, 200000, rng, pi)
            t = time.perf_counter()
            bsq, info = fo.bisection(p, r, return_info=True)
            res.append(dict(pi=pi, bsq=bsq, psi=bsq * pi / (1 - pi), m=info["m"], t=time.perf_counter() - t))
            print(dist, res[-1], flush=True)
        out["mc"][dist] = res

if want("big"):
    rng = np.random.default_rng(6)
    p, r = sample("D3", 1000000, rng, 0.1)
    t = time.perf_counter(); bsq, info = fo.bisection(p, r, return_info=True); t = time.perf_counter() - t
    out["mc"]["D3_big"] = dict(n=1000000, pi=0.1, psi=bsq * 0.1 / 0.9, m=info["m"], t=t)
    print(out["mc"]["D3_big"])

json.dump(out, open(OUT, "w"), indent=1)
