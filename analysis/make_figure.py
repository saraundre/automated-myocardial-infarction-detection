"""Figures for the self-audit. Two PNGs per figure (light / dark surfaces) for a
<picture> element in the README.

Figure 1 reads results.json, written by honest_split.py -- no number is
transcribed by hand. Run honest_split.py first.
Figure 2 plots the per-class accuracies reported in 2022 (transcribed constants
from the 2022 notebook -- they cannot be recomputed) against per-class duplication
rate, read from duplication_rates.json, written by leakage_proof.py. Run
leakage_proof.py first too.
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures"); os.makedirs(OUT, exist_ok=True)
_rpath = os.path.join(HERE, "results.json")
if not os.path.exists(_rpath):
    raise SystemExit("results.json not found - run `python honest_split.py` first.")
R = json.load(open(_rpath))

NAMES = ["ALMI", "AMI", "ASMI", "ILMI", "IMI", "IPLMI", "IPMI", "LMI", "NORM", "PMI"]
y = np.concatenate([np.load(os.path.join(HERE, "..", "v1_2022", "committed_arrays", f))
                    for f in ("yTrain.npy", "yTest.npy")])
rows_per_class = {n: int((y == i).sum()) for i, n in enumerate(NAMES)}
distinct = R["per_class_distinct"]
orig = R["results"]["1-NN"]["A_original"]["per_class"]
dedup = R["results"]["1-NN"]["C_dedup"]["per_class"]

# name, reported-2022 CNN, 1-NN original, 1-NN dedup mean, sd, copies, distinct
D = [(n, R["cnn_2022"][n], 100 * orig[n], 100 * dedup[n][0], 100 * dedup[n][1],
      rows_per_class[n] / distinct[n], distinct[n]) for n in NAMES]
D.sort(key=lambda t: -t[5])

THEMES = {
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6",
                  rep="#f47230", hon="#257de0", ring="#ffffff", rule="#d8d8d8"),
    "dark":  dict(surface="#191919", text="#efefef", muted="#9c9c9c", grid="#333333",
                  rep="#e76624", hon="#338ced", ring="#191919", rule="#3a3a3a"),
}

def frame(ax, T):
    ax.set_facecolor(T["surface"]); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(T["grid"]); ax.spines[s].set_linewidth(1.0)
    ax.tick_params(colors=T["muted"], labelsize=10, length=0)

def titles(fig, T, title, sub):
    fig.text(0.012, 0.975, title, color=T["text"], fontsize=15, fontweight="bold",
             va="top", ha="left")
    fig.text(0.012, 0.912, sub, color=T["muted"], fontsize=10.2, va="top", ha="left")

# ------------------------------------------------- figure 1: same model, two splits
for mode, T in THEMES.items():
    fig, ax = plt.subplots(figsize=(9.6, 6.2), dpi=200)
    fig.patch.set_facecolor(T["surface"]); frame(ax, T)
    ypos = np.arange(len(D))[::-1]
    ax.xaxis.grid(True, color=T["grid"], linewidth=0.8)

    for i, (nm, cnn, o, h, sd, infl, nd) in enumerate(D):
        yy = ypos[i]
        ax.plot([h, o], [yy, yy], color=T["rule"], linewidth=2, zorder=1,
                solid_capstyle="round")
        ax.errorbar(h, yy, xerr=sd, fmt="none", ecolor=T["muted"], elinewidth=1.3,
                    capsize=3.5, zorder=2, alpha=0.9)
        ax.scatter([o], [yy], s=115, c=T["rep"], edgecolors=T["ring"], linewidths=2, zorder=4)
        ax.scatter([h], [yy], s=115, c=T["hon"], edgecolors=T["ring"], linewidths=2, zorder=4)
        drop = o - h
        big = drop > 5
        ax.text(106.5, yy, "%+.0f" % -drop, fontsize=10.2, va="center", ha="right",
                color=T["text"] if big else T["muted"],
                fontweight="bold" if big else "normal")
        ax.text(116.5, yy, "%.0f×" % infl if infl >= 2 else "1×",
                color=T["muted"], fontsize=10.2, va="center", ha="right")
        ax.text(127.5, yy, "%d" % nd, color=T["muted"], fontsize=10.2,
                va="center", ha="right")

    ax.set_yticks(ypos); ax.set_yticklabels([d[0] for d in D], fontsize=11)
    for t in ax.get_yticklabels():
        t.set_color(T["text"])
    ax.set_xlim(70, 130); ax.set_ylim(-0.9, len(D) - 0.1)
    ax.set_xticks([75, 80, 85, 90, 95, 100])
    ax.set_xlabel("Per-class recall, 1-nearest-neighbour (%)", color=T["muted"],
                  fontsize=10.5, labelpad=9)
    for xx, lab in ((106.5, "drop"), (116.5, "copies"), (127.5, "distinct")):
        ax.text(xx, len(D) - 0.55, lab, color=T["muted"], fontsize=9.6,
                ha="right", va="center", style="italic")

    h_ = [plt.Line2D([], [], marker="o", linestyle="", markersize=10,
                     markerfacecolor=T["rep"], markeredgecolor=T["ring"], markeredgewidth=2,
                     label="Original 2022 split (beat-level, duplicates straddle it)"),
          plt.Line2D([], [], marker="o", linestyle="", markersize=10,
                     markerfacecolor=T["hon"], markeredgecolor=T["ring"], markeredgewidth=2,
                     label="Deduplicated 5-fold CV, one row per distinct vector (±1 sd)")]
    ax.legend(handles=h_, loc="upper left", bbox_to_anchor=(0.0, -0.105), frameon=False,
              fontsize=10, labelcolor=T["text"], handletextpad=0.6, borderpad=0).set_zorder(5)
    titles(fig, T, "Same model, two splits. Only the duplicated classes fall.",
           "PTB-XL 10-class MI localisation. One nearest-neighbour classifier at both ends, so only the "
           "split changes.\nRows ordered by how many copies of each record the resampler made.")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.845, bottom=0.185)
    p = os.path.join(OUT, "reported_vs_honest_%s.png" % mode)
    fig.savefig(p, facecolor=T["surface"]); plt.close(fig); print("wrote", p)

# ------------------------------------------------- figure 2: what 2022 reported
# Read from leakage_proof.py rather than retyping. Typing these rounded to 1 dp and
# recomputing r gives 0.9935 where the measurement gives 0.9936; a figure disagreeing
# with its own caption is not a defect this repository can afford.
_dpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "duplication_rates.json")
if not os.path.exists(_dpath):
    raise SystemExit("duplication_rates.json not found - run `python leakage_proof.py` first.")
_d = json.load(open(_dpath))
DUP = _d["duplication_rate_pct"]


def _sci(v):
    """Render a p-value as 3.9x10^-5, matching how the README writes it."""
    m, e = ("%.1e" % v).split("e")
    sup = str(int(e)).replace("-", "−")
    return "%s×10%s" % (m, sup.translate(str.maketrans("0123456789−", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")))
DOWN = {"ASMI", "IMI", "NORM"}
xs_ = np.array([DUP[n] for n in NAMES]); ys_ = np.array([R["cnn_2022"][n] for n in NAMES])
r_p = np.corrcoef(xs_, ys_)[0, 1]
SOLO = {"ILMI": (0, -1.3), "AMI": (0, -1.3), "NORM": (5.0, 0.0),
        "ASMI": (5.0, 0.62), "IMI": (5.0, -0.62)}
for mode, T in THEMES.items():
    fig, ax = plt.subplots(figsize=(8.6, 5.8), dpi=200)
    fig.patch.set_facecolor(T["surface"]); frame(ax, T)
    ax.grid(True, color=T["grid"], linewidth=0.8)
    gx = np.linspace(-3, 103, 50); m, b = np.polyfit(xs_, ys_, 1)
    ax.plot(gx, m * gx + b, color=T["muted"], linewidth=2, linestyle=(0, (5, 4)),
            zorder=1, alpha=0.7)
    for grp, lab, col in ((True, "Down-sampled to 1,000, never duplicated", "hon"),
                          (False, "Up-sampled to 1,000 by SMOTE-NC on file paths", "rep")):
        sel = [i for i, n in enumerate(NAMES) if (n in DOWN) == grp]
        ax.scatter(xs_[sel], ys_[sel], s=130, c=T[col], edgecolors=T["ring"],
                   linewidths=2, zorder=3, label=lab)
    for nm, (dx, dy) in SOLO.items():
        i = NAMES.index(nm)
        lead = dict(arrowstyle="-", color=T["muted"], linewidth=1.0,
                    shrinkA=2, shrinkB=9) if abs(dy) > 0.3 else None
        ax.annotate(nm, xy=(xs_[i], ys_[i]), xytext=(xs_[i] + dx, ys_[i] + dy),
                    color=T["text"], fontsize=10.5, va="center",
                    ha="left" if dx > 0 else "center", zorder=4, arrowprops=lead)
    ax.annotate("ALMI, LMI, IPMI,\nIPLMI, PMI\nall at or above 99% duplicated,\nall at or above 99.7% reported",
                xy=(99.3, 99.78), xytext=(68, 98.9), color=T["text"], fontsize=10.2,
                va="center", ha="right", linespacing=1.45, zorder=4,
                arrowprops=dict(arrowstyle="-", color=T["muted"], linewidth=1.1,
                                shrinkA=6, shrinkB=10))
    ax.set_xlim(-6, 110); ax.set_ylim(82.4, 101.4)
    ax.set_xlabel("Share of the class's test rows that appear verbatim in training (%)",
                  color=T["muted"], fontsize=10.5, labelpad=9)
    ax.set_ylabel("Per-class accuracy reported in 2022 (%)", color=T["muted"],
                  fontsize=10.5, labelpad=9)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.135), frameon=False, fontsize=10,
              labelcolor=T["text"], handletextpad=0.6, borderpad=0).set_zorder(5)
    titles(fig, T, "What was reported in 2022 tracks duplication, not difficulty",
           "Pearson r = %.4f   ·   Spearman ρ = %.3f (p = %s)   ·   n = %d classes"
           % (r_p, _d["spearman_rho"], _sci(_d["spearman_p"]), len(NAMES)))
    fig.subplots_adjust(left=0.095, right=0.975, top=0.845, bottom=0.215)
    p = os.path.join(OUT, "duplication_vs_accuracy_%s.png" % mode)
    fig.savefig(p, facecolor=T["surface"]); plt.close(fig); print("wrote", p)
