# CDnet 2014 experiment (Sec. 4.6 of Pierard et al.), run with the authors' code and with our binary search.
# Input : ../cdnet/raw/<method id>.csv  (TP, FP, FN, TN of every method on every video, from changedetection.net)
# Output: ../data/cdnet_results.json
import csv, glob, json, os, time, warnings
import numpy as np
import fastopt as fo
import utils as u
import authors_impl as au
warnings.filterwarnings("ignore")

RAW = "../cdnet/raw"
files = sorted(glob.glob(os.path.join(RAW, "*.csv")))
data = {}                                   # video -> list of (TP, FP, FN, TN)
for f in files:
    for r in csv.DictReader(open(f)):
        data.setdefault(r["video"], []).append([int(r[k]) for k in ("TP", "FP", "FN", "TN")])


def best_time(fun, runs=5):
    best, out = np.inf, None
    for _ in range(runs):
        t = time.perf_counter(); out = fun(); t = time.perf_counter() - t
        best = min(best, t)
    return best, out


def strictly_opposite(s1, s2):
    a = np.sign(s1[:, None] - s1[None, :]); b = np.sign(s2[:, None] - s2[None, :])
    return int(np.sum(a * b < 0) // 2)


def probs(f, pr, re, bsq):
    return u.f_beta(pr, re, bsq / (1 + bsq))


rows = []
for video, cm in data.items():
    cm = np.array(cm, dtype=float)
    tp, fp, fn, tn = cm.T
    pr_raw, re_raw = u.precision_recall(tp, fp, fn, tn)
    # --- authors' code: duplicates removal, tie breaking, swap values, median
    t_auth, bsq_auth = best_time(lambda: au.authors_pipeline(pr_raw.copy(), re_raw.copy()))
    # --- ours: same preprocessing (linear time) + binary search
    def ours():
        p, r, _ = u.clean(pr_raw, re_raw)
        return fo.bisection(p, r)
    t_ours, bsq_ours = best_time(ours)
    pr, re, keep = u.clean(pr_raw, re_raw)
    n = len(pr)
    m = u.count_inversions(pr, re)
    f_auth, f_ours = probs(None, pr, re, bsq_auth), probs(None, pr, re, bsq_ours)
    tot = (tp + fp + fn + tn)[0]
    pi_pos = (tp + fn)[0] / tot
    E_fp, E_fn = (fp[keep] / tot).mean(), (fn[keep] / tot).mean()
    res = dict(video=video, n_raw=len(tp), n=n, m=int(m), pairs=n * (n - 1) // 2, pi_pos=pi_pos,
               t_auth=t_auth, t_ours=t_ours, bsq_auth=bsq_auth, bsq_ours=bsq_ours,
               opposite_pairs=strictly_opposite(f_auth, f_ours),
               A_auth=float(u.count_disagreements(pr, f_auth)), A_ours=float(u.count_disagreements(pr, f_ours)),
               tau_pr_re=1 - 2 * m / (n * (n - 1) / 2), heur_x=E_fp / (E_fp + E_fn))
    for name, bsq in [("F1", 1.0), ("SIVF", (1 - pi_pos) / pi_pos), ("Heuristic", E_fp / E_fn),
                      ("Authors", bsq_auth), ("Ours", bsq_ours)]:
        f = u.f_beta(pr, re, bsq / (1 + bsq))
        O, t1, t2 = u.optimality(pr, re, f)
        res["O_" + name] = O
        if name == "F1":
            res["p_same"] = (t1 + t2) / 2
            res["p_wrong"] = abs(t1 - t2) / 4
    rows.append(res)
    print(video, n, m, round(np.sqrt(bsq_auth), 4), round(np.sqrt(bsq_ours), 4), res["opposite_pairs"],
          f"{t_auth*1e3:.2f}ms {t_ours*1e3:.2f}ms", flush=True)

json.dump(rows, open("../data/cdnet_results.json", "w"), indent=1)
