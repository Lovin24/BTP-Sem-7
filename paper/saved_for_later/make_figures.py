"""Draws Figures 1 and 2 of the paper from a small random example.
Run:  python make_figures.py   (needs numpy and matplotlib)"""
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
    "axes.linewidth": 0.6, "axes.edgecolor": "#444444",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.color": "#333333", "ytick.color": "#333333", "pdf.fonttype": 42,
})
INK, MUTED, GRID = "#1a1a1a", "#666666", "#d9d9d9"
PREC, REC, BAL = "#0072B2", "#D55E00", "#009E73"          # precision side, recall side, balanced
# Okabe-Ito order (colour-blind safe), one fixed colour per classifier
CAT = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#000000"]

# ---------------- example: n classifiers --------------------------------------------------
rng = np.random.default_rng(14)
n = 7
p = rng.uniform(0.35, 0.95, n)
r = np.clip(1.15 - p + rng.normal(0, 0.12, n), 0.2, 0.97)
order = np.argsort(-p)                     # rename so that c_1 has the highest precision
p, r = p[order], r[order]
u, v = 1 / p, 1 / r

def F(w, i):
    return 1.0 / ((1 - w) * u[i] + w * v[i])

def ranking(w):
    return np.argsort(np.argsort((1 - w) * u + w * v))

def disagreements(a, b):
    return sum((a[i] - a[j]) * (b[i] - b[j]) < 0 for i, j in itertools.combinations(range(n), 2))

rank_p = ranking(0.0)
K = disagreements(rank_p, ranking(1.0))
cross = []
for i, j in itertools.combinations(range(n), 2):
    du, dv = u[i] - u[j], v[i] - v[j]
    if du * dv < 0:
        cross.append((du / (du - dv), i, j))
cross.sort()
ts = np.array([c[0] for c in cross])
assert len(ts) == K and K % 2 == 0
lo_b, hi_b = ts[K // 2 - 1], ts[K // 2]            # weights where C(w) = K/2
C = lambda w: disagreements(rank_p, ranking(w))
print(f"n={n} K={K} balanced band=({lo_b:.4f}, {hi_b:.4f})  C(F1)={C(0.5)}")

REF = [(0.0, "precision"), (0.2, r"$F_{0.5}$"), (0.5, r"$F_{1}$"), (0.8, r"$F_{2}$"), (1.0, "recall")]

def top_axis(ax):
    t = ax.secondary_xaxis("top")
    t.set_xticks([x for x, _ in REF]); t.set_xticklabels([s for _, s in REF], fontsize=7.5)
    t.tick_params(length=2.5, pad=1.5, colors="#333333")
    for s in ("top",):
        t.spines[s].set_color("#444444")

def frame(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel(r"recall weight $w=\beta^2/(1+\beta^2)$")

def steps(values_at_t, start):
    xs, ys = [0.0], [start]
    for t, val in zip(ts, values_at_t):
        xs += [t, t]; ys += [ys[-1], val]
    xs.append(1.0); ys.append(ys[-1])
    return xs, ys

# ================= Figure 1 ===============================================================
fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.75), gridspec_kw={"wspace": 0.36})
ws = np.linspace(0, 1, 400)

# (a) F-score of every classifier against the recall weight
for t in ts:
    a.axvline(t, color=GRID, lw=0.6, zorder=0)
a.axvspan(lo_b, hi_b, color=BAL, alpha=0.18, lw=0, zorder=0)
for i in range(n):
    a.plot(ws, [F(w, i) for w in ws], color=CAT[i], lw=1.3, zorder=2)
for t, i, j in cross:
    a.plot(t, F(t, i), "o", ms=3.6, color="white", mec=INK, mew=0.8, zorder=4)
# direct labels at both ends, nudged apart so they never overlap
def place(ys, gap):
    idx = np.argsort(ys); out = np.array(ys, float)
    for k in range(1, len(idx)):
        if out[idx[k]] - out[idx[k - 1]] < gap:
            out[idx[k]] = out[idx[k - 1]] + gap
    return out
yl = place([F(0, i) for i in range(n)], 0.034)
yr = place([F(1, i) for i in range(n)], 0.034)
for i in range(n):
    a.text(1.015, yr[i], rf"$c_{i+1}$", color=CAT[i], ha="left", va="center", fontsize=7.5)
frame(a); top_axis(a)
a.set_ylabel(r"$F_\beta$ of each classifier")
a.set_title("(a) F-score of each classifier", loc="left", pad=16)
ymin, ymax = a.get_ylim()
a.annotate("swap of two\nclassifiers", xy=(cross[-1][0], F(cross[-1][0], cross[-1][1])),
           xytext=(0.62, ymin + 0.08 * (ymax - ymin)), fontsize=7, color=INK, ha="center",
           arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, mutation_scale=7))
a.text((lo_b + hi_b) / 2, ymin + 0.03 * (ymax - ymin), "balanced", color=BAL, fontsize=7,
       ha="center", va="bottom", fontweight="bold")

# (b) disagreements with the precision ranking and with the recall ranking
b.axvspan(lo_b, hi_b, color=BAL, alpha=0.18, lw=0, zorder=0)
xs, ys = steps(range(1, K + 1), 0)
b.plot(xs, ys, color=PREC, lw=1.6, label=r"with the precision ranking, $C(w)$", zorder=3)
xs, ys = steps(range(K - 1, -1, -1), K)
b.plot(xs, ys, color=REC, lw=1.6, ls=(0, (4, 1.5)), label=r"with the recall ranking, $K-C(w)$", zorder=3)
b.axhline(K / 2, color=MUTED, lw=0.6, ls=":", zorder=1)
cF1 = C(0.5)
b.plot([0.5, 0.5], [K - cF1, cF1], color=INK, lw=0.6, zorder=2)
b.plot(0.5, cF1, "o", ms=3.5, color=PREC, zorder=4); b.plot(0.5, K - cF1, "o", ms=3.5, color=REC, zorder=4)
b.annotate(f"$F_1$: {cF1} vs {K - cF1}\n(not balanced)", xy=(0.5, (cF1 + K - cF1) / 2), xytext=(0.58, K * 0.62),
           fontsize=7, color=INK, va="center", arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, mutation_scale=7))
b.annotate(f"balanced: {K//2} vs {K//2}", xy=((lo_b + hi_b) / 2, K / 2), xytext=(0.36, K * 0.93),
           fontsize=7, color=BAL, fontweight="bold", va="center",
           arrowprops=dict(arrowstyle="-|>", lw=0.6, color=BAL, mutation_scale=7))
frame(b); top_axis(b)
b.set_ylim(-0.3, K + 0.6); b.set_yticks([0, K // 2, K]); b.set_yticklabels(["0", rf"$K/2={K//2}$", rf"$K={K}$"])
b.set_ylabel("pairwise disagreements", labelpad=2)
b.set_title("(b) Disagreements with the two end rankings", loc="left", pad=16)
b.legend(loc="center right", bbox_to_anchor=(1.0, 0.34), frameon=False, fontsize=7, handlelength=2.2)
fig.savefig("figures/monotone.pdf", bbox_inches="tight")
plt.close(fig)

# ================= Figure 2 ===============================================================
T = 5
lo, hi, hist = 0.0, 1.0, []
for s in range(1, T + 1):
    w = (lo + hi) / 2
    c = C(w)
    keep = "left" if c >= K / 2 else "right"
    hist.append((s, lo, hi, w, c, keep))
    if c >= K / 2: hi = w
    else: lo = w

fig, ax = plt.subplots(figsize=(3.35, 2.25))
ax.axvspan(lo_b, hi_b, color=BAL, alpha=0.18, lw=0, zorder=0)
labels = []
for s, l, h, w, c, keep in hist:
    y = T - s
    ax.plot([l, h], [y, y], color="#9cb9d9", lw=6, solid_capstyle="butt", zorder=1)
    nl, nh = (l, w) if keep == "left" else (w, h)
    ax.plot([nl, nh], [y, y], color=PREC, lw=6, solid_capstyle="butt", zorder=2)
    ax.plot([w, w], [y - 0.3, y + 0.3], color=INK, lw=1.0, zorder=3)
    sign = r"\geq" if c >= K / 2 else "<"
    labels.append(rf"step {s}:  $C={c}\,{sign}\,{K//2}$")
ax.set_yticks([T - s for s in range(1, T + 1)]); ax.set_yticklabels(labels, fontsize=7.5)
ax.set_ylim(-0.75, T - 0.4)
ax.set_xlim(0, 1); ax.set_xticks(np.linspace(0, 1, 6))
ax.set_xlabel(r"recall weight $w$")
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.tick_params(axis="y", length=0, pad=4)
ax.text(hi_b + 0.015, -0.55, "balanced", color=BAL, fontsize=7.5, ha="left", va="center", fontweight="bold")
from matplotlib.lines import Line2D
handles = [Line2D([], [], color="#9cb9d9", lw=6), Line2D([], [], color=PREC, lw=6),
           Line2D([], [], color=INK, lw=1.0)]
ax.legend(handles, ["current interval", "half kept", "tested $w$"], loc="lower center",
          bbox_to_anchor=(0.42, 1.0), ncol=3, frameon=False, fontsize=7.3, handlelength=1.5, columnspacing=1.0)
fig.savefig("figures/search.pdf", bbox_inches="tight")
plt.close(fig)
for hrow in hist: print(hrow)
