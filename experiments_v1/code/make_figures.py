# Builds every figure of the paper from ../data/*.json and the CADA-RRE leaderboard.
import json, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.decomposition import PCA
import fastopt as fo
import utils as u
warnings.filterwarnings("ignore")

for f in font_manager.findSystemFonts():
    if "texgyretermes" in f.lower():
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.edgecolor": "#444444", "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": False,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "lines.linewidth": 1.2,
})
BLUE, ORANGE, GREEN, PURPLE, INK, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#7b4fd0", "#222222", "#b9b9b9"
COL = 3.25        # one column (inches)
FULL = 6.875      # full text width
FIG = "../figures/"

# ---------------------------------------------------------------------- data
ids, tp, fp, fn, tn = u.load_data("../data/CADA-RRE.json")
pr0, re0 = u.precision_recall(tp, fp, fn, tn)
pr, re, keep = u.clean(pr0, re0)
n = len(pr)
th = u.swap_points(pr, re)                     # beta^2 values of the swaps
tb = th / (1 + th)                             # same in b
m = len(th)
bsq_opt = float(np.median(th)); b_opt = bsq_opt / (1 + bsq_opt)
pairs = n * (n - 1) / 2

def ranks_at(b):
    return (-u.f_beta(pr, re, b)).argsort().argsort() + 1

# ====================================================================== Fig. 2: isometrics in ROC
def iso_fig():
    priors = [0.9, 0.5, 0.1]
    scores = [(r"$F_0 = Pr$", 0.0), (r"$F_{1/2}$", 0.25 / 1.25), (r"$F_1$", 0.5), (r"$F_2$", 0.8),
              (r"$F_\infty = Re$", 1.0), (r"$SIF_1$", None)]
    g = np.linspace(1e-4, 1, 400)
    FPR, TPR = np.meshgrid(g, g)
    fig, axes = plt.subplots(3, 6, figsize=(FULL, 3.55), sharex=True, sharey=True)
    for r, pi in enumerate(priors):
        for c, (lab, b) in enumerate(scores):
            ax = axes[r, c]
            tpp, fpp, fnp = pi * TPR, (1 - pi) * FPR, pi * (1 - TPR)
            if b is None:                       # skew-insensitive F1 = 2 TPR / (TPR + FPR + 1)
                Z = 2 * TPR / (TPR + FPR + 1); psi = 1.0
            else:
                Z = tpp / (tpp + (1 - b) * fpp + b * fnp)
                psi = np.inf if b == 1 else (b / (1 - b)) * pi / (1 - pi)
            ax.contour(FPR, TPR, Z, levels=np.arange(0.05, 0.96, 0.1), colors=BLUE, linewidths=0.5)
            ax.plot([0, 1], [0, 1], color=GRAY, lw=0.5, ls=":")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            if r == 0:
                ax.set_title(lab)
            if c == 0:
                ax.set_ylabel(rf"$\pi_+={pi}$" + "\nTPR")
            if r == 2:
                ax.set_xlabel("FPR")
            if np.isfinite(psi):
                ax.text(0.97, 0.04, rf"$\psi={psi:.2g}$", ha="right", va="bottom", fontsize=6, color=INK)
    fig.subplots_adjust(wspace=0.12, hspace=0.12)
    fig.savefig(FIG + "isometrics.pdf"); plt.close(fig)

# ====================================================================== Fig. 3: CADA-RRE manifold
def cada_fig():
    bs = np.linspace(0, 1, 3001)
    F = np.array([u.f_beta(pr, re, b) for b in bs])
    # walk along the path: start from the Pr ranking and apply the m swaps in increasing order of beta
    sw = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(n):
            for j in range(i + 1, n):
                t = -(1 / pr[i] - 1 / pr[j]) / (1 / re[i] - 1 / re[j])
                if np.isfinite(t) and t >= 0:
                    sw.append((t, i, j))
    sw.sort()
    r = ranks_at(0.0).astype(float); R = [r.copy()]
    for t, i, j in sw:
        r[i], r[j] = r[j], r[i]; R.append(r.copy())
    R = np.array(R)
    assert np.all(R[-1] == ranks_at(1.0))
    Rn = np.unique(R, axis=0).shape[0]
    edges = np.concatenate([[0.0], [t / (1 + t) for t, _, _ in sw]])
    pca = PCA(2).fit(R); Z = pca.transform(R); ev = pca.explained_variance_ratio_.sum()
    A = np.array([u.count_disagreements(pr, u.f_beta(pr, re, b)) for b in bs])
    V = (A / pairs) ** 2 + ((m - A) / pairs) ** 2

    fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.05), gridspec_kw=dict(wspace=0.32))
    a = ax[0]
    for t in tb:
        a.axvline(t, color="#e3e3e3", lw=0.5, zorder=0)
    a.plot(bs, F, color="#8aa9cf", lw=0.8)
    a.axvline(b_opt, color=GREEN, lw=2.2, alpha=0.85, label=rf"optimal, $\beta^\star={np.sqrt(bsq_opt):.3f}$")
    a.axvline(0.5, color=INK, lw=0.9, ls="--", label=r"$F_1$")
    a.set_xlim(0, 1); a.set_ylim(0, 1.02)
    a.set_xlabel(r"$b=\beta^2/(1+\beta^2)$"); a.set_ylabel(r"$F_\beta$")
    a.legend(loc="upper left", handlelength=1.4, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, borderpad=0.25)
    a.set_title("(a) $F_\\beta$ of the 16 methods", loc="left")

    a = ax[1]
    a.plot(Z[:, 0], Z[:, 1], color=GRAY, lw=0.8, zorder=1)
    a.scatter(Z[:, 0], Z[:, 1], s=6, color="#8aa9cf", zorder=2)
    k_opt = int(np.ceil(m / 2))
    k_f1 = int(np.sum(np.array([t for t, _, _ in sw]) < 1.0))
    for k, lab, c, mk in [(0, "$Pr$", BLUE, "s"), (len(R) - 1, "$Re$", ORANGE, "s"),
                          (k_f1, "$F_1$", INK, "D"), (k_opt, "optimal", GREEN, "o")]:
        a.scatter(Z[k, 0], Z[k, 1], s=34, color=c, marker=mk, zorder=3, edgecolor="white", lw=0.8)
        a.annotate(lab, (Z[k, 0], Z[k, 1]), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK)
    a.set_xlabel("PC 1"); a.set_ylabel("PC 2")
    a.set_title(f"(b) manifold of the {Rn} rankings", loc="left")

    a = ax[2]
    a.plot(bs, V, color=PURPLE, lw=1.1, drawstyle="steps-post")
    a.axvline(b_opt, color=GREEN, lw=2.2, alpha=0.85)
    a.axvline(0.5, color=INK, lw=0.9, ls="--")
    a.set_xlim(0, 1); a.set_xlabel(r"$b$"); a.set_ylabel(r"$\sigma^2(\beta)$")
    a.set_title("(c) Fréchet variance", loc="left")
    fig.savefig(FIG + "cada_manifold.pdf"); plt.close(fig)
    return dict(rankings=int(Rn), pca_var=float(ev))

# ====================================================================== rank trajectories
def ranks_fig():
    bs = np.linspace(0, 1, 1500)
    Rk = np.array([ranks_at(b) for b in bs])
    hl = {12: (BLUE, "M12"), 7: (ORANGE, "M7"), 15: (GREEN, "M15")}
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    for i in range(n):
        if i not in hl:
            ax.plot(bs, Rk[:, i], color=GRAY, lw=0.7)
    for i, (c, lab) in hl.items():
        ax.plot(bs, Rk[:, i], color=c, lw=1.6, label=f"{lab} ($Pr$={pr[i]:.2f}, $Re$={re[i]:.2f})")
    ax.axvline(b_opt, color=GREEN, lw=2, alpha=0.45); ax.axvline(0.5, color=INK, lw=0.8, ls="--")
    ax.text(b_opt, 0.2, "optimal", fontsize=6.5, ha="center", va="bottom", color=INK)
    ax.text(0.5, 0.2, "$F_1$", fontsize=6.5, ha="center", va="bottom", color=INK)
    ax.set_ylim(16.6, 0.3); ax.set_yticks([1, 4, 8, 12, 16]); ax.set_xlim(0, 1)
    ax.set_xlabel(r"$b$"); ax.set_ylabel("rank")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, fontsize=6.2, handlelength=1.4, columnspacing=1.0)
    fig.savefig(FIG + "cada_ranks.pdf"); plt.close(fig)

# ====================================================================== bisection trace
def bisection_fig():
    bs = np.linspace(0, 1, 2001)
    A = np.array([u.count_disagreements(pr, u.f_beta(pr, re, b)) for b in bs])
    lo, hi, probes = 0.0, 1.0, []
    while hi - lo > 1e-12:
        mid = (lo + hi) / 2
        a = u.count_inversions(pr, u.f_beta(pr, re, mid))
        probes.append((mid, a))
        if a >= m / 2: hi = mid
        else: lo = mid
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    ax.step(bs, A, where="post", color=BLUE, lw=1.4, label=r"$A(b)=d(Pr,F_b)$")
    ax.step(bs, m - A, where="post", color=ORANGE, lw=1.4, label=r"$B(b)=d(F_b,Re)$")
    ax.axhline(m / 2, color=GRAY, lw=0.6, ls=":")
    ax.axvline(hi, color=GREEN, lw=1.8, alpha=0.8, label=rf"$b^\star={hi:.4f}$")
    for k, (mid, a) in enumerate(probes[:4]):
        ax.plot([mid], [m + 2.2], marker="v", ms=4.5, color=INK, clip_on=False)
        ax.annotate(str(k + 1), (mid, m + 2.2), xytext=(0, 3.5), textcoords="offset points", ha="center",
                    fontsize=6, color=INK, annotation_clip=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, m + 1)
    ax.set_xlabel(r"$b$"); ax.set_ylabel("discordant pairs")
    ax.legend(loc="center right", handlelength=1.4)
    fig.savefig(FIG + "bisection.pdf"); plt.close(fig)
    return probes[:8]

# ====================================================================== running time and memory
def runtime_fig():
    J = json.load(open("../data/bench_local.json"))
    rows = [r for r in J["rows"] if "time" in r]
    ram = J["info"]["ram_gib"]
    meth = [("authors", "authors' reference code", ORANGE, "s"),
            ("cf_vec", "closed form (NumPy)", PURPLE, "D"),
            ("ours_py", "binary search (Python)", BLUE, "^"),
            ("ours_vec", "binary search (NumPy, ours)", GREEN, "o")]
    def series(k, key):
        R = sorted([r for r in rows if r["method"] == k], key=lambda r: r["n"])
        return np.array([r["n"] for r in R], float), np.array([r[key] for r in R], float)
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.25), gridspec_kw=dict(wspace=0.28))
    a = ax[0]
    for k, lab, c, mk in meth:
        x, y = series(k, "time")
        a.loglog(x, y, marker=mk, ms=3.5, color=c, label=lab, lw=1.2)
    x = np.array([1e3, 1e6])
    a.loglog(x, 1.2e-8 * x ** 2, color=GRAY, lw=0.7, ls="--"); a.text(1.3e5, 1.2e-8 * 1.3e5 ** 2 * 0.35, r"$\propto n^2$", fontsize=6.5, ha="left")
    a.loglog(x, 2.0e-6 * x * np.log2(x), color=GRAY, lw=0.7, ls="-."); a.text(1.2e5, 2.0e-6 * 1.2e5 * np.log2(1.2e5) * 0.18, r"$\propto n\log n$", fontsize=6.5)
    a.set_xlabel("number of methods $n$"); a.set_ylabel("time to find $\\beta^\\star$ (s)")
    a.set_ylim(5e-5, 3e2)
    a.legend(loc="upper left", fontsize=6.3, handlelength=1.6)
    a.grid(True, which="major", color="#ececec", lw=0.5)
    a.set_title("(a) running time", loc="left")
    a = ax[1]
    for k, lab, c, mk in meth:
        x, y = series(k, "mem")
        ok = x >= 1000                     # below this the increase is smaller than the interpreter noise
        a.loglog(x[ok], np.maximum(y[ok], 0.1), marker=mk, ms=3.5, color=c, label=lab, lw=1.2)
    a.axhline(ram * 1024, color=INK, lw=0.6, ls="--")
    a.text(1.2e3, ram * 1024 * 1.5, f"RAM available ({ram:.1f} GiB)", fontsize=6, ha="left")
    a.set_xlabel("number of methods $n$"); a.set_ylabel("extra peak memory (MiB)"); a.set_ylim(5e-2, 3e4)
    a.legend(loc="lower right", fontsize=6.3, handlelength=1.6)
    a.grid(True, which="major", color="#ececec", lw=0.5)
    a.set_title("(b) peak memory (measured)", loc="left")
    fig.savefig(FIG + "runtime.pdf"); plt.close(fig)

# ====================================================================== lambda trajectories
def lambda_fig():
    lams = np.linspace(0, 1, 201)
    Rk = np.array([(-fo.f_beta_sq(pr, re, fo.bisection(pr, re, lam=l))).argsort().argsort() + 1 for l in lams])
    hl = {12: (BLUE, "M12"), 7: (ORANGE, "M7"), 15: (GREEN, "M15"), 0: (PURPLE, "M0")}
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    for i in range(n):
        if i not in hl:
            ax.plot(lams, Rk[:, i], color=GRAY, lw=0.7, drawstyle="steps-post")
    for i, (c, lab) in hl.items():
        ax.plot(lams, Rk[:, i], color=c, lw=1.6, drawstyle="steps-post")
        ax.annotate(lab, (1.0, Rk[-1, i]), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6.5, color=INK)
    ax.axvline(0.5, color=GREEN, lw=2, alpha=0.35)
    ax.set_ylim(16.6, 0.3); ax.set_yticks([1, 4, 8, 12, 16]); ax.set_xlim(0, 1)
    ax.set_xlabel(r"share $\lambda$ of contested pairs resolved in favour of $Re$"); ax.set_ylabel("rank")
    fig.savefig(FIG + "lambda.pdf"); plt.close(fig)

# ====================================================================== optimal beta vs priors (Monte Carlo)
def priors_fig():
    mc = json.load(open("../data/experiments_local.json"))["mc"]
    p = np.linspace(0.01, 0.99, 300)
    fig, ax = plt.subplots(figsize=(COL, 2.05))
    ax.plot(p, 0.61585 * (1 - p) / (p + 0.61585 * (1 - p)), color=BLUE, lw=1.0, label=r"analytical, $\Pi_3$")
    ax.plot(p, 0.48 * (1 - p) / (p + 0.48 * (1 - p)), color=ORANGE, lw=1.0, label=r"analytical, $\Pi_4$")
    for d, c, mk, lab in [("D3", BLUE, "o", r"$\Pi_3$, binary search"), ("D4", ORANGE, "s", r"$\Pi_4$, binary search"),
                          ("D5", GREEN, "^", r"$\Pi_5$, binary search")]:
        P = np.array([r["pi"] for r in mc[d]]); B = np.array([r["bsq"] for r in mc[d]])
        ax.plot(P, B / (1 + B), marker=mk, ms=3.6, lw=0 if d != "D5" else 0.8, color=c, label=lab)
    ax.plot(p, 0.5 + 0 * p, color=INK, lw=0.8, ls="--", label=r"$F_1$")
    ax.plot(p, 1 - p, color=INK, lw=0.8, ls=":", label=r"$SIVF$")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel(r"positive prior $\pi_+$"); ax.set_ylabel(r"optimal $b^\star$")
    ax.legend(loc="upper right", fontsize=5.6, handlelength=1.5, ncol=1, bbox_to_anchor=(1.04, 1.04))
    fig.savefig(FIG + "priors.pdf"); plt.close(fig)

# ====================================================================== CDnet 2014
def cdnet_fig():
    R = json.load(open("../data/cdnet_results.json"))
    ba = np.sqrt([r["bsq_auth"] for r in R]); bo = np.sqrt([r["bsq_ours"] for r in R])
    fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.15), gridspec_kw=dict(wspace=0.36))
    a = ax[0]
    a.plot([0.2, 40], [0.2, 40], color=GRAY, lw=0.7, ls="--")
    a.scatter(ba, bo, s=12, color=BLUE, edgecolor="white", lw=0.4, zorder=3)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(0.2, 40); a.set_ylim(0.2, 40)
    a.set_xlabel(r"$\beta^\star$, authors' code"); a.set_ylabel(r"$\beta^\star$, our binary search")
    a.set_title("(a) optimal $\\beta$ per video", loc="left")
    a = ax[1]
    order = np.argsort([r["O_F1"] for r in R])
    xs = np.arange(len(R))
    for k, lab, c, mk in [("O_SIVF", r"$SIVF$", ORANGE, "s"), ("O_F1", r"$F_1$", BLUE, "o"),
                          ("O_Heuristic", "heuristic", PURPLE, "^"), ("O_Ours", "ours (optimal)", GREEN, "D")]:
        v = np.array([R[i][k] for i in order]) * 100
        a.plot(xs, v, marker=mk, ms=2.6, lw=0, color=c, label=lab)
    a.set_ylim(45, 102); a.set_xlabel("video (sorted by $\\mathcal{O}$ of $F_1$)"); a.set_ylabel(r"degree of optimality $\mathcal{O}$ (%)")
    a.set_xticks([0, 26, 52]); a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), fontsize=6.2, handlelength=1.0, ncol=4, columnspacing=0.7, handletextpad=0.3)
    a.set_title("(b) how close each score is", loc="left")
    a = ax[2]
    x = np.array([r["heur_x"] for r in R]); bs = np.array([r["bsq_ours"] for r in R]); y = bs / (1 + bs)
    a.scatter(x, y, s=12, color=BLUE, edgecolor="white", lw=0.4, zorder=3)
    c = np.corrcoef(x, y)[0, 1]
    a.text(0.04, 0.93, f"Pearson $r={c:.3f}$", transform=a.transAxes, fontsize=7, va="top")
    a.set_xlim(0, 1); a.set_ylim(0, 1)
    a.set_xlabel(r"$\mathbb{E}[PFP]\,/\,(\mathbb{E}[PFP]+\mathbb{E}[PFN])$"); a.set_ylabel(r"optimal $b^\star$")
    a.set_title("(c) predicting $\\beta^\\star$", loc="left")
    fig.savefig(FIG + "cdnet.pdf"); plt.close(fig)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["iso", "cada", "ranks", "bis", "run", "lam", "pri"]
    info = {}
    if "iso" in which: iso_fig()
    if "cada" in which: info["cada"] = cada_fig()
    if "ranks" in which: ranks_fig()
    if "bis" in which: info["probes"] = bisection_fig()
    if "run" in which: runtime_fig()
    if "lam" in which: lambda_fig()
    if "pri" in which: priors_fig()
    if "cd" in which: cdnet_fig()
    print(info)


