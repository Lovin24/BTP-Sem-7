"""E001: reproduce the upstream notebook's key numbers on CADA-RRE.

Three things:
  A) Execute an untouched copy of upstream/code_for_finite_sets_of_performances.ipynb
     (inside the run folder, never in upstream/) and parse the printed numbers.
  B) Recompute the same numbers with src/btp, following upstream preprocessing
     (duplicate removal + epsilon tie resolution + scipy tau).
  C) Recompute with src/btp "clean" path: confusion matrices directly, duplicates removed,
     no epsilon perturbation, half-count tie convention; all four baselines; plus a dense
     beta grid scan of the Frechet variance (Eq. 8) to check Eq. 12 is a minimizer.

Run:  .venv/Scripts/python experiments/e001_reproduce_upstream.py
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from btp import kendall, metrics, optimal, optimality, preprocess
from btp.io import load_leaderboard_json
from btp.runs import ROOT, new_run, save_json

UPSTREAM = ROOT / "upstream"
NB = "code_for_finite_sets_of_performances.ipynb"
DATA = UPSTREAM / "data" / "CADA-RRE.json"

run = new_run("e001_reproduce_upstream", dict(
    data=str(DATA.relative_to(ROOT)), notebook=f"upstream/{NB}", seed=None,
    note="deterministic; no randomness involved"))

# ---------------------------------------------------------------- A) upstream notebook
nbdir = run / "upstream_exec"
if nbdir.exists():
    shutil.rmtree(nbdir)
(nbdir / "data").mkdir(parents=True)
shutil.copy(UPSTREAM / NB, nbdir / NB)
shutil.copy(DATA, nbdir / "data" / DATA.name)
env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf8"}
subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                "--output", "executed.ipynb", NB], cwd=nbdir, check=True, env=env)
subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", "executed.ipynb"],
               cwd=nbdir, check=True, env=env)

import json
nb = json.load(open(nbdir / "executed.ipynb", encoding="utf8"))
text = "\n".join("".join(o.get("text", "")) for c in nb["cells"] for o in c.get("outputs", [])
                 if o.get("output_type") == "stream")
(run / "upstream_stdout.txt").write_text(text, encoding="utf8")


def grab(pattern, occurrence=0):
    m = re.findall(pattern, text)
    return float(m[occurrence]) if len(m) > occurrence else float("nan")


num = r"([-+0-9.eE]+)"
up = {
    "n_after_dedup": grab(r"There remains (\d+) entities"),
    "tau_pr_re": grab(r"τ\(Pr;Re\) = " + num),
    "F1_tau_pr_f": grab(r"τ\(Pr;Fβ\) = " + num, 0),
    "F1_tau_f_re": grab(r"τ\(Fβ;Re\) = " + num, 0),
    "F1_O": grab(r"𝒪 = " + num, 0),
    "opt_b": grab(r"b = " + num),
    "opt_beta": grab(r"β = " + num + r"\n"),
    "opt_tau_pr_f": grab(r"τ\(Pr;Fβ\) = " + num, 1),
    "opt_tau_f_re": grab(r"τ\(Fβ;Re\) = " + num, 1),
    "opt_O": grab(r"𝒪 = " + num, 1),
    "num_rankings": grab(r"There are (\d+) different rankings"),
    "beta_max_like_pr": grab(r"All Fβ with β < " + num),
    "beta_min_like_re": grab(r"All Fβ with β > " + num),
    "pca_total_var": grab(r"Total explained variance ratio: " + num),
}

# ---------------------------------------------------------------- B) our code, upstream path
ids, tn, fp, fn, tp = load_leaderboard_json(DATA)
ptn, pfp, pfn, ptp = metrics.normalize(tn, fp, fn, tp)
pr0, re0 = metrics.precision(pfp, pfn, ptp), metrics.recall(pfp, pfn, ptp)
keep = preprocess.remove_duplicate_pr_re(pr0, re0)
pr, re_, eps = preprocess.resolve_ties(pr0[keep], re0[keep])
theta_up = optimal.swap_points_from_pr_re(pr, re_)
bsq_up = optimal.beta_sq_optimal(theta_up)


def scipy_row(bsq):
    f = metrics.f_beta_from_pr_re(pr, re_, bsq)
    t1 = scipy.stats.kendalltau(pr, f).statistic
    t2 = scipy.stats.kendalltau(f, re_).statistic
    return t1, t2, optimality.degree_of_optimality(t1, t2)["O"], preprocess.has_ties(f)


f1_t1, f1_t2, f1_O, _ = scipy_row(1.0)
op_t1, op_t2, op_O, op_ties = scipy_row(bsq_up)
b_lim = np.unique(np.concatenate([theta_up / (1 + theta_up), [0, 1]]))
ours_B = {
    "n_after_dedup": int(keep.sum()),
    "tau_pr_re": scipy.stats.kendalltau(pr, re_).statistic,
    "F1_tau_pr_f": f1_t1, "F1_tau_f_re": f1_t2, "F1_O": f1_O,
    "opt_b": bsq_up / (1 + bsq_up), "opt_beta": np.sqrt(bsq_up),
    "opt_tau_pr_f": op_t1, "opt_tau_f_re": op_t2, "opt_O": op_O,
    "num_rankings": len(b_lim) - 1,
    "beta_max_like_pr": float(np.sqrt(metrics.b_to_beta_sq(b_lim[1]))),
    "beta_min_like_re": float(np.sqrt(metrics.b_to_beta_sq(b_lim[-2]))),
    "pca_total_var": float("nan"),  # not re-implemented (figure-only quantity)
}

# With S swaps (S odd) the best split is (S-1)/2 vs (S+1)/2, so O_max = 1 - 1/(2S) < 1.
S_up = len(theta_up)
ours_B_extra = dict(num_swaps_upstream_path=S_up,
                    max_achievable_O=1 - 1 / (2 * S_up) if S_up % 2 else 1.0,
                    num_distinct_swaps=int(len(np.unique(theta_up))))

rows = []
for k in up:
    a, b = up[k], ours_B[k]
    match = bool(np.isclose(a, b, rtol=1e-6, atol=1e-6)) if np.isfinite(b) else None
    rows.append(dict(quantity=k, upstream_notebook=a, ours_upstream_path=b, match=match))
cmp = pd.DataFrame(rows)
cmp.to_csv(run / "comparison_upstream_vs_ours.csv", index=False)

# ---------------------------------------------------------------- C) our clean path, all baselines
sel = np.flatnonzero(keep)
P = [x[sel] for x in (ptn, pfp, pfn, ptp)]
base = pd.DataFrame(optimality.compare_baselines(*P))
base.to_csv(run / "baselines_clean.csv", index=False)

# dense scan of Frechet variance over b in (0,1) using the clean path
prc, rec = metrics.precision(*P[1:]), metrics.recall(*P[1:])
theta_c = optimal.swap_points(*P[1:])
bgrid = np.linspace(0, 1, 4001)
dpr = np.empty_like(bgrid)
dre = np.empty_like(bgrid)
for k, b in enumerate(bgrid):
    f = metrics.f_beta(*P[1:], metrics.b_to_beta_sq(b))
    dpr[k], dre[k] = kendall.kendall_distance(prc, f), kendall.kendall_distance(f, rec)
fv = dpr ** 2 + dre ** 2
bstar = float(optimal.beta_sq_optimal(theta_c) / (1 + optimal.beta_sq_optimal(theta_c)))
f_star = metrics.f_beta(*P[1:], optimal.beta_sq_optimal(theta_c))
fv_star = kendall.kendall_distance(prc, f_star) ** 2 + kendall.kendall_distance(f_star, rec) ** 2
scan = dict(grid_min_frechet=float(fv.min()), frechet_at_eq12=float(fv_star),
            grid_argmin_b_range=[float(bgrid[fv <= fv.min() + 1e-12].min()),
                                 float(bgrid[fv <= fv.min() + 1e-12].max())],
            eq12_b=bstar, eq12_is_minimizer=bool(fv_star <= fv.min() + 1e-12),
            num_swaps=int(len(theta_c)), n=int(len(prc)),
            max_achievable_O_if_odd_swaps=None)
if len(theta_c) % 2 == 1:
    npairs = len(prc) * (len(prc) - 1) / 2
    d = len(theta_c) / npairs
    scan["max_achievable_O_if_odd_swaps"] = 1 - (0.5 / npairs) / d  # |d1-d2|/2 = 0.5/npairs
pd.DataFrame(dict(b=bgrid, d_pr_f=dpr, d_f_re=dre, frechet=fv)).to_csv(run / "frechet_scan.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(bgrid, fv, "k-", lw=1)
for c, (name, r) in enumerate(base.set_index("method").iterrows()):
    ax[0].axvline(r.beta_sq / (1 + r.beta_sq), ls="--", lw=1.2, color=f"C{c}", label=f"{name} (O={r.O:.3f})")
ax[0].set_xlabel("b = β²/(1+β²)"); ax[0].set_ylabel("Fréchet variance σ²(β) (Eq. 8)")
ax[0].set_title("CADA-RRE (n=16): Fréchet variance"); ax[0].legend(fontsize=8)
ax[1].plot(bgrid, 1 - 2 * dpr, label="τ(Pr;Fβ)")
ax[1].plot(bgrid, 1 - 2 * dre, label="τ(Fβ;Re)")
ax[1].axvline(bstar, color="g", lw=2, alpha=.5, label="Eq. 12")
ax[1].set_xlabel("b"); ax[1].set_title("Kendall τ along the Fβ geodesic"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(run / "frechet_and_tau_vs_b.png", dpi=150)

save_json(run / "summary.json", dict(upstream=up, ours_upstream_path=ours_B, upstream_path_extra=ours_B_extra,
                                     tie_epsilon_used=eps, ties_in_F_at_opt_upstream_path=bool(op_ties),
                                     baselines_clean=base.to_dict("records"), frechet_scan=scan))

pd.set_option("display.width", 200)
print(cmp.to_string(index=False))
print()
print(base[["method", "beta_sq", "beta", "tau_pr_f", "tau_f_re", "O", "p_agree", "p_cross",
            "geodesic_residual", "priors_fixed"]].to_string(index=False))
print()
print(scan)
print(ours_B_extra)
print("run dir:", run)
