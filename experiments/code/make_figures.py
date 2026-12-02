# make_figures.py
# Makes the figures of the paper (vector pdf) from the saved results, and the table of the
# real leaderboards (LaTeX rows).
#   python make_figures.py
# Figures go to ../../paper/figures (the figures folder of the paper), the table to ../results/table_real.tex

import csv
import glob
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import leaderboards
from methods import prepare, ranking, disagreements

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
FIGURES = os.path.join(HERE, "..", "..", "paper", "figures")

def heat(sp, text):
    # LaTeX: speedup cell shaded in blue, darker the bigger the gain (nothing when the binary search is slower)
    return "\\cellcolor{wintext!%d}\\textbf{%s}" % (int(8 + min(sp, 19) * 2.2), text) if sp > 1 else text

BLUE = "#2a78d6"       # our binary search
ORANGE = "#eb6834"     # closed form
GRAY = "#8a8985"
INK = "#2b2b2a"

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.5,
    "legend.frameon": False, "lines.linewidth": 1.4, "pdf.fonttype": 42,
})
COLUMN = 3.3          # inches, one column of the paper
OFFSETS = {"closed_numpy": (5, -3, "left")}

NAMES = {"closed_numpy": "closed form", "ours_numpy": "binary search"}
STYLE = {"closed_numpy": (ORANGE, "-"), "ours_numpy": (BLUE, "-")}


def read_timings():
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "timings.csv"))))
    synth, real, failed = {}, {}, {}
    for r in rows:
        if r["kind"] == "real":
            real.setdefault(r["leaderboard"], {})[r["method"]] = r
        elif r["status"] == "ok":
            synth.setdefault((r["kind"], r["method"]), []).append(
                (int(r["n"]), float(r["seconds"]), float(r["extra_peak_mb"])))
        else:
            failed[(r["kind"], r["method"])] = (int(r["leaderboard"]), r["status"])
    for k in synth:
        synth[k].sort()
    return synth, real, failed


def slope(points, n_min=2048):
    # exponent b of time = a * n^b, fitted on the sizes n >= n_min
    n = np.array([x[0] for x in points if x[0] >= n_min], dtype=float)
    s = np.array([x[1] for x in points if x[0] >= n_min])
    return np.polyfit(np.log(n), np.log(s), 1)[0]


def real_results():
    out = {}
    for f in glob.glob(os.path.join(RESULTS, "real", "*.json")):
        d = json.load(open(f))
        out[d["name"]] = d
    return out


def short(name):
    return name.replace("OpenML-", "").replace("MagicTelescope", "Magic").replace("bank-marketing", "bank")


# ------------------------------------------------------------------ figure: time and memory against n

def fig_scaling(synth, real, failed, fits):
    fig, axes = plt.subplots(1, 2, figsize=(2 * COLUMN + 0.3, 2.35))
    axes[0].set_xlim(10, 2e7)
    axes[1].set_xlim(10, 2e7)
    for ax, col, ylabel in [(axes[0], 1, "time (s)"), (axes[1], 2, "extra peak memory (MB)")]:
        for m in ["closed_numpy", "ours_numpy"]:
            pts = synth[("uniform", m)]
            n = [x[0] for x in pts]
            y = [max(x[col], 0.05) if col == 2 else x[col] for x in pts]
            color, ls = STYLE[m]
            label = NAMES[m] + (", slope %.2f" % fits[m] if col == 1 else "")
            ax.plot(n, y, ls, color=color, label=label)
            if ("uniform", m) in failed:
                # the next size could not be run: a cross at that size, at the height of the last run
                nf, status = failed[("uniform", m)]
                ax.plot([nf], [y[-1]], "x", color=color, ms=5, mew=1.3, clip_on=False)
                if col == 1:
                    txt = "out of memory" if status == "out of memory" else "over 120 s"
                    dx, dy, ha = OFFSETS[m]
                    ax.annotate(txt, (nf, y[-1]), xytext=(dx, dy), textcoords="offset points", fontsize=6,
                                color=INK, ha=ha)
        # real leaderboards
        for name, d in real.items():
            for m, mk in [("closed_numpy", "s"), ("ours_numpy", "o")]:
                r = d[m]
                if r["status"] == "ok":
                    y = float(r["seconds"]) if col == 1 else max(float(r["extra_peak_mb"]), 0.05)
                    ax.plot([int(r["n"])], [y], mk, ms=4.2, mfc="white", mec=STYLE[m][0], mew=1.1, zorder=5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("number of methods $n$")
        ax.set_ylabel(ylabel)
    # reference slopes on the time panel
    ax = axes[0]
    n = np.array([2e3, 2e5])
    ax.plot(n, 2.0e-11 * n ** 2, ":", color=GRAY, lw=1)
    ax.text(2.4e5, 2.0e-11 * 4e10, "$\\propto n^2$", color=GRAY, fontsize=7, va="center")
    n = np.array([2e3, 4e6])
    ax.plot(n, 3e-8 * n * np.log2(n), ":", color=GRAY, lw=1)
    ax.text(4.8e6, 3e-8 * 4e6 * np.log2(4e6), "$\\propto n\\log n$", color=GRAY, fontsize=7, va="center")
    ax.set_ylim(1e-5, 300)
    ax.text(0.02, 0.98, "(a)", transform=ax.transAxes, va="top", fontsize=8)
    # memory limit on the memory panel
    ax = axes[1]
    ax.axhline(3072, color=GRAY, lw=0.8, ls=":")
    ax.text(18, 3072 * 1.25, "memory limit (3 GB)", color=GRAY, fontsize=6)
    ax.set_ylim(0.05, 2e4)
    ax.text(0.02, 0.98, "(b)", transform=ax.transAxes, va="top", fontsize=8)
    # one legend for both panels, real leaderboards included
    h, l = axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], ls="", marker="s", ms=4.2, mfc="white", mec=ORANGE, mew=1.1),
          plt.Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec=BLUE, mew=1.1)]
    l += ["real leaderboards, closed form", "real leaderboards, binary search"]
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01), columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=2)
    fig.savefig(os.path.join(FIGURES, "scaling.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ figure: speedup against n

def fig_speedup(synth, real):
    fig, ax = plt.subplots(figsize=(COLUMN, 2.0))
    crossing = None
    for kind, mk in [("uniform", None), ("correlated", "^"), ("anticorrelated", "v"),
                     ("clustered", "D"), ("imbalanced", "P")]:
        a = dict((x[0], x[1]) for x in synth.get((kind, "closed_numpy"), []))
        b = dict((x[0], x[1]) for x in synth.get((kind, "ours_numpy"), []))
        n = sorted(set(a) & set(b))
        s = [a[k] / b[k] for k in n]
        if mk is None:
            ax.plot(n, s, "-", color=BLUE, label="random, uniform")
            for k in range(1, len(n)):
                if s[k - 1] < 1 <= s[k]:
                    crossing = (n[k - 1], n[k])
        else:
            ax.plot(n, s, mk, ls="", ms=3.4, mfc="white", mec=BLUE, mew=0.9, label="random, " + kind)
    for name, d in real.items():
        a, b = d["closed_numpy"], d["ours_numpy"]
        if a["status"] == "ok" and b["status"] == "ok":
            ax.plot([int(a["n"])], [float(a["seconds"]) / float(b["seconds"])], "o", ms=4.2, color=ORANGE,
                    zorder=5)
    ax.plot([], [], "o", ms=4.2, color=ORANGE, ls="", label="real leaderboards")
    ax.axhline(1, color=GRAY, lw=0.8, ls=":")
    if crossing:
        ax.axvspan(crossing[0], crossing[1], color="#e4e3df", lw=0)
        ax.text(crossing[1] * 1.15, 0.13, "same speed\nbetween $n=%d$\nand $%d$" % crossing, fontsize=6, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of methods $n$")
    ax.set_ylabel("speedup (closed form time / ours)")
    ax.set_ylim(0.08, 30)
    ax.legend(loc="upper left", ncol=1, handlelength=1.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "speedup.pdf"))
    plt.close(fig)
    return crossing


# ------------------------------------------------------------------ figure: C(w) on a real leaderboard

def fig_count(name="MOT17", steps=6):
    p, r = leaderboards.load(name)
    u, v = prepare(p, r)
    order_p = np.arange(len(u))
    K = disagreements(order_p, np.argsort(v, kind="stable"))
    # C(w) is a step function: it changes only at crossing points, so a fine grid is enough to draw it
    w = np.linspace(0, 1, 4001)
    c = np.array([disagreements(order_p, ranking(u, v, x)) for x in w])
    fig, ax = plt.subplots(figsize=(COLUMN, 1.95))
    ax.plot(w, c / 1000, color=BLUE, lw=1.2, drawstyle="steps-post", label="$C(w)$, disagreements with precision")
    ax.plot(w, (K - c) / 1000, color=ORANGE, lw=1.2, drawstyle="steps-post", label="$K-C(w)$, disagreements with recall")
    ax.axhline(K / 2000, color=GRAY, lw=0.8, ls=":")
    ax.text(0.985, K / 2000 + 0.2, "$K/2$", color=GRAY, fontsize=7, ha="right", va="bottom")
    # the first steps of the binary search
    lo, hi = 0.0, 1.0
    for s in range(1, steps + 1):
        mid = (lo + hi) / 2
        cm = disagreements(order_p, ranking(u, v, mid))
        ax.plot([mid], [cm / 1000], "o", ms=3.6, mfc="white", mec=INK, mew=0.9, zorder=5)
        if s <= 3:
            ax.annotate(str(s), (mid, cm / 1000), xytext=(2, 3), textcoords="offset points", fontsize=6.5,
                        color=INK)
        if cm >= K / 2:
            hi = mid
        else:
            lo = mid
    ax.set_xlabel("recall weight $w$")
    ax.set_ylabel("pairs (thousands)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, K / 1000 * 1.02)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.1), handlelength=1.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "count.pdf"))
    plt.close(fig)
    return K


# ------------------------------------------------------------------ table of the real leaderboards

def table(real_runs, real_times):
    order = ["CADA-RRE", "MOT15", "MOT16", "MOT17", "MOT20", "OpenML-adult", "OpenML-jm1",
             "OpenML-bank-marketing", "OpenML-nomao", "OpenML-MagicTelescope", "OpenML-electricity"]

    def secs(r):
        if r["status"] != "ok":
            return "o.o.m." if r["status"] == "out of memory" else "--"
        x = float(r["seconds"])
        return "%.2g" % x if x < 0.01 else "%.2f" % x if x < 10 else "%.1f" % x

    def big(k):
        return "%d" % k if k < 1e5 else "%.1f\\,M" % (k / 1e6)

    lines = []
    for name in order:
        d, t = real_runs[name], real_times[name]
        same = d["closed_form"]["pairs_ordered_differently_from_ours"] == 0
        sp = float(t["closed_numpy"]["seconds"]) / float(t["ours_numpy"]["seconds"])
        lines.append("%s & %d & %s & %.3f & %s & %s & %s & %s \\\\" % (
            short(name), d["n"], big(d["K"]), d["ours"]["beta"],
            secs(t["closed_numpy"]), secs(t["ours_numpy"]),
            heat(sp, "%.1f" % sp), "yes" if same else "no"))
    open(os.path.join(RESULTS, "table_real.tex"), "w").write("\n".join(lines) + "\n")


def table_synthetic(synth, failed, sizes=(4096, 16384, 32768, 46341, 262144, 1048576, 4194304)):
    # uniform random leaderboards: K, time and memory of the two NumPy programs, speedup
    import synthetic
    from methods import count_inversions
    cf = dict((x[0], x) for x in synth[("uniform", "closed_numpy")])
    ours = dict((x[0], x) for x in synth[("uniform", "ours_numpy")])
    def thou(x):
        return format(int(round(x)), ",").replace(",", "{,}")

    def kfmt(K):
        if K < 1e9:
            return "%.1f\\,M" % (K / 1e6)
        e = int(np.floor(np.log10(K)))
        return "$%.1f\\times10^{%d}$" % (K / 10 ** e, e)

    def mem(x):
        return "${<}1$" if x < 0.5 else thou(x)

    lines = []
    for n in sizes:
        u, v = prepare(*synthetic.make("uniform", n))
        K = count_inversions(np.argsort(v, kind="stable"))
        o = ours[n]
        if n in cf:
            c = cf[n]
            first = "%.2f & %s" % (c[1], thou(c[2]))
            sp = heat(c[1] / o[1], "%.1f" % (c[1] / o[1]))
        elif ("uniform", "closed_numpy") in failed and n >= failed[("uniform", "closed_numpy")][0]:
            first, sp = "o.o.m. & o.o.m." if n == failed[("uniform", "closed_numpy")][0] else "-- & --", "--"
        else:
            first, sp = "-- & --", "--"
        lines.append("%s & %s & %s & %.2f & %s & %s \\\\" % (thou(n), kfmt(K), first, o[1], mem(o[2]), sp))
    open(os.path.join(RESULTS, "table_synthetic.tex"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    os.makedirs(FIGURES, exist_ok=True)
    synth, real_times, failed = read_timings()
    fits = {m: slope(synth[("uniform", m)]) for m in NAMES}
    fig_scaling(synth, real_times, failed, fits)
    crossing = fig_speedup(synth, real_times)
    K = fig_count()
    real_runs = real_results()
    table(real_runs, real_times)
    table_synthetic(synth, failed)
    summary = {"fitted_slopes_uniform_n_from_2048": fits, "speedup_crossing_uniform": crossing,
               "largest_n": {m: synth[("uniform", m)][-1][0] for m in NAMES},
               "failed": {"%s %s" % k: v for k, v in failed.items()}}
    json.dump(summary, open(os.path.join(RESULTS, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))
