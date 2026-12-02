# makes the figures used in the report (run from report/latex)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.append("../../notebooks")   # notebooks/utils.py
import utils as u

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#555555", "axes.linewidth": 0.8, "xtick.color": "#333333", "ytick.color": "#333333",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.bbox": "tight",
})
BLUE, ORANGE, AQUA, INK, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#222222", "#bdbdbd"

ids, tp, fp, fn, tn = u.load_data("../../authors_code/data/CADA-RRE.json")
pr_raw, re_raw = u.precision_recall(tp, fp, fn, tn)
pr, re, keep = u.clean(pr_raw, re_raw)
n = len(pr)
theta = u.swap_points(pr, re)
b_opt = np.median(theta) / (1 + np.median(theta))

# ---------- Fig 1: F_b curves ----------
bs = np.linspace(0, 1, 2001)
F = np.array([u.f_beta(pr, re, b) for b in bs])
fig, ax = plt.subplots(figsize=(6.3, 3.1))
for t in theta:
    ax.axvline(t / (1 + t), color="#dddddd", lw=0.6, zorder=0)
ax.plot(bs, F, color="#7a9cc6", lw=1.0)
ax.axvline(b_opt, color=AQUA, lw=2, label=rf"optimal ($\beta={np.sqrt(b_opt/(1-b_opt)):.3f}$)")
ax.axvline(0.5, color=INK, lw=1.2, ls="--", label=r"$F_1$ ($\beta=1$)")
ax.set_xlabel(r"$b=\beta^2/(1+\beta^2)$   (0 = precision, 1 = recall)")
ax.set_ylabel(r"$F_\beta$")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(False)
ax.legend(loc="lower right")
fig.savefig("figures/fbeta_curves.pdf"); plt.close(fig)

# ---------- Fig 2: A(b), B(b) and the binary search probes ----------
bs2 = np.linspace(0, 1, 1500)
A = [u.count_disagreements(pr, u.f_beta(pr, re, b)) for b in bs2]
B = [u.count_disagreements(u.f_beta(pr, re, b), re) for b in bs2]
lo, hi, probes = 0.0, 1.0, []
while hi - lo > 1e-12:
    mid = (lo + hi) / 2
    f = u.f_beta(pr, re, mid)
    a, b_ = u.count_disagreements(pr, f), u.count_disagreements(f, re)
    probes.append((mid, a, b_))
    if a >= b_:
        hi = mid
    else:
        lo = mid
fig, ax = plt.subplots(figsize=(6.3, 3.1))
ax.step(bs2, A, where="post", color=BLUE, lw=2, label=r"$A(b)$: disagreements with $Pr$")
ax.step(bs2, B, where="post", color=ORANGE, lw=2, label=r"$B(b)$: disagreements with $Re$")
ax.axvline(hi, color=AQUA, lw=2, label=rf"binary search result, $b^*={hi:.4f}$")
for k, (m, a, b_) in enumerate(probes[:6]):
    ax.plot([m], [45.5], marker="v", ms=7, color=INK, mec="white", mew=1.2, clip_on=False)
    ax.annotate(str(k + 1), (m, 45.5), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color=INK)
ax.set_xlabel(r"$b$"); ax.set_ylabel("number of pairs")
ax.set_xlim(0, 1); ax.set_ylim(0, 47)
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.22))
fig.savefig("figures/binary_search.pdf"); plt.close(fig)

# ---------- Fig 3: rank of every method vs b ----------
bs3 = np.linspace(0, 1, 800)
ranks = np.array([(-u.f_beta(pr, re, b)).argsort().argsort() + 1 for b in bs3])
fig, ax = plt.subplots(figsize=(6.3, 3.4))
hl = {12: (BLUE, "M12 (Pr = 1.00, Re = 0.18)"), 7: (ORANGE, "M7 (Pr = 0.75, Re = 0.27)"), 15: ("#008300", "M15 (Pr = 0.56, Re = 0.82)")}
for i in range(n):
    if i not in hl:
        ax.plot(bs3, ranks[:, i], color=GRAY, lw=0.9)
for i, (c, lab) in hl.items():
    ax.plot(bs3, ranks[:, i], color=c, lw=2, label=lab)
ax.axvline(b_opt, color=AQUA, lw=2, alpha=0.8)
ax.axvline(0.5, color=INK, lw=1.2, ls="--")
ax.text(b_opt + 0.01, 16.6, "optimal", fontsize=8, color=INK)
ax.text(0.51, 16.6, r"$F_1$", fontsize=8, color=INK)
ax.set_ylim(16.9, 0.5); ax.set_yticks([1, 4, 8, 12, 16]); ax.set_xlim(0, 1)
ax.set_xlabel(r"$b$"); ax.set_ylabel("rank"); ax.grid(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8.5)
fig.savefig("figures/ranks.pdf"); plt.close(fig)

# ---------- Fig 4: degree of optimality ----------
betas = {"$F_1$": 1.0, "SIVF": (tn[0] + fp[0]) / (tp[0] + fn[0]),
         "Heuristic\n(Eq. 22)": fp[keep].sum() / fn[keep].sum(), "Optimal\n(Eq. 12 / ours)": b_opt / (1 - b_opt)}
O = [u.optimality(pr, re, u.f_beta(pr, re, v / (1 + v)))[0] for v in betas.values()]
fig, ax = plt.subplots(figsize=(5.0, 2.6))
ax.set_axisbelow(True)
bars = ax.bar(range(4), O, width=0.55, color=BLUE)
for k, v in enumerate(O):
    ax.text(k, v + 0.02, f"{v:.3f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(range(4)); ax.set_xticklabels(list(betas.keys()))
ax.set_ylim(0, 1.1); ax.set_ylabel(r"degree of optimality $\mathcal{O}$"); ax.grid(axis="x", visible=False)
fig.savefig("figures/optimality.pdf"); plt.close(fig)

print("b_opt", b_opt, "probes", len(probes), "O", [round(o, 4) for o in O])
for k, p in enumerate(probes[:8]):
    print(k + 1, p)
