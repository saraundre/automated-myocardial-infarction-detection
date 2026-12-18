"""
Render the rebuild figures. Every number is read from results/*.json.

fig 1  recall at the natural prior | recall rebalanced | threshold-free AUROC
       -- the three panels together are the point: panel 1 alone says the task
       is impossible, and panel 3 shows that reading is an artefact of argmax.
fig 2  exact vs within-territory recall for the rare classes.

Each renders light and dark for a <picture> block.
Usage:  python make_figures.py
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
LEVELS = None
ROOT = os.path.normpath(os.path.join(HERE, ".."))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

SERIES = {"12sl": ("#257de0", "#338ced", "o"), "unig": ("#f47230", "#e76624", "s"),
          "ecgdeli": ("#00b894", "#00a888", "^")}
LABEL = {"12sl": "GE 12SL", "unig": "Uni-G", "ecgdeli": "ECGDeli"}
THEME = {"light": ("#ffffff", "#191919", "#5c5c5c", "#e4e4e4"),
         "dark":  ("#191919", "#efefef", "#9c9c9c", "#333333")}


def style(ax, mode, grid_axis="x"):
    surface, tprim, tsec, grid = THEME[mode]
    ax.set_facecolor(surface)
    ax.tick_params(axis="x", colors=tsec, labelsize=9)
    ax.tick_params(axis="y", length=0)
    getattr(ax, f"{grid_axis}axis").grid(True, color=grid, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(grid)


def metric_panel(ax, res, classes, model, metric, mode, show_y, xlim, xlabel, title):
    surface, tprim, tsec, grid = THEME[mode]
    offs = np.linspace(0.26, -0.26, len(SERIES))
    for si, (alg, (cl, cd, mk)) in enumerate(SERIES.items()):
        key = f"{alg}:{model}"
        if key not in res["conditions"]:
            continue
        c = res["conditions"][key]
        col = cl if mode == "light" else cd
        ys = np.arange(len(classes)) + offs[si]
        if metric == "recall":
            xs = [c["per_class_recall"][k] * 100 for k in classes]
            ci = [c["recall_ci95_exact"][k] for k in classes]
            lo = [v[0] * 100 for v in ci]; hi = [v[1] * 100 for v in ci]
        else:
            # The finest localisation comparison each class permits.
            #   has siblings -> level 3, scored against siblings only
            #   is its own territory (LMI, PMI) -> level 2, against all other MI
            # One-vs-rest is not plotted at all: 64% of a rare class's negatives
            # are NORM, so it can be earned by MI-vs-normal detection alone.
            lv = LEVELS["conditions"].get(f"{alg}_{model}") if LEVELS else None
            if lv is None:
                continue
            xs, lo, hi = [], [], []
            for k in classes:
                r = lv.get(k)
                if r is None:
                    xs.append(np.nan); lo.append(np.nan); hi.append(np.nan); continue
                if r.get("level3_siblings") is not None:
                    xs.append(r["level3_siblings"])
                    a, b = r.get("level3_ci95") or [np.nan, np.nan]
                else:
                    xs.append(r["level2_within_mi"])
                    a, b = (c.get("auroc_within_mi_ci95", {}).get(k) or [np.nan, np.nan])
                lo.append(a); hi.append(b)
        ax.hlines(ys, lo, hi, color=col, linewidth=2, alpha=0.55, zorder=2)
        ax.plot(xs, ys, mk, color=col, markersize=6.5, zorder=3,
                markeredgecolor=surface, markeredgewidth=1.3,
                label=LABEL[alg] if show_y else None)
    if metric == "auroc":
        ax.axvline(0.5, color=tsec, linestyle=(0, (4, 3)), linewidth=1.1, zorder=1)
        ax.text(0.505, len(classes) - 0.45, "chance", color=tsec, fontsize=8.5, va="bottom")
    ax.set_yticks(np.arange(len(classes)))
    ax.set_yticklabels([f"{k}   n={res['class_counts'][k]:,}" for k in classes],
                       color=tprim, fontsize=9.6)
    if not show_y:
        ax.tick_params(labelleft=False)
    ax.set_ylim(len(classes) - 0.5, -0.5)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, color=tsec, fontsize=9.5)
    ax.set_title(title, color=tprim, fontsize=10.5, pad=8, loc="left")
    style(ax, mode)


def fig_main(res, mode):
    surface, tprim, tsec, _ = THEME[mode]
    classes = sorted(res["classes"], key=lambda c: -res["class_counts"][c])
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 0.40 * len(classes) + 2.8),
                             sharey=True, facecolor=surface)
    metric_panel(axes[0], res, classes, "rf", "recall", mode, True, (-2, 102),
                 "recall (%)", "Recall: RF at the natural prior")
    metric_panel(axes[1], res, classes, "rf_bal", "recall", mode, False, (-2, 102),
                 "recall (%)", 'Recall: same RF, class_weight="balanced"')
    metric_panel(axes[2], res, classes, "rf", "auroc", mode, False, (0.45, 1.01),
                 "AUROC at the finest level each class permits",
                 "Localisation AUROC: siblings only")
    fig.suptitle("Recall collapses where the class is rare. High recall is not "
                 "evidence of good localisation.",
                 color=tprim, fontsize=14.5, x=0.008, y=0.985, ha="left", fontweight="bold")
    fig.text(0.008, 0.918,
             f"Leave-one-fold-out over all 10 patient-stratified PTB-XL folds · "
             f"{res['n_records']:,} records / {res['n_patients']:,} patients · "
             f"recall bars are exact (Clopper-Pearson) 95% intervals; AUROC bars are "
             f"patient-level bootstrap ({res['n_bootstrap']:,} resamples).\nPanel 3 scores each class "
             f"against its SIBLINGS in the same infarct territory, so chance is a true 0.5 and no "
             f"credit is earned for telling MI from normal, or one territory from another.\n"
             f"LMI and PMI are each their own territory and have no siblings, so they are scored "
             f"against all other infarctions. NORM is not an MI class.",
             color=tsec, fontsize=9, ha="left", va="top")
    h, l = axes[0].get_legend_handles_labels()
    leg = fig.legend(h, l, loc="lower left", bbox_to_anchor=(0.008, -0.004),
                     ncol=3, frameon=False, fontsize=9.5)
    for t in leg.get_texts():
        t.set_color(tprim)
    fig.tight_layout(rect=[0, 0.055, 1, 0.888])
    out = os.path.join(FIG, f"fine_recall_{mode}.png")
    fig.savefig(out, dpi=200, facecolor=surface)
    plt.close(fig)
    print("wrote", out)


def fig_territory(conf, mode, key="12sl:rf"):
    surface, tprim, tsec, grid = THEME[mode]
    w = conf["within_territory"][key]
    cls = sorted(w, key=lambda c: -w[c]["within_territory_pct"])
    exact = [w[c]["exact_pct"] for c in cls]
    within = [w[c]["within_territory_pct"] for c in cls]
    c_exact = SERIES["12sl"][0 if mode == "light" else 1]
    c_within = SERIES["unig"][0 if mode == "light" else 1]
    fig, ax = plt.subplots(figsize=(10.4, 0.52 * len(cls) + 2.6), facecolor=surface)
    ys = np.arange(len(cls))
    ax.hlines(ys, exact, within, color=tsec, linewidth=1.6, alpha=0.45, zorder=2)
    ax.plot(exact, ys, "o", color=c_exact, markersize=9, zorder=3,
            markeredgecolor=surface, markeredgewidth=1.5, label="exact label correct")
    ax.plot(within, ys, "D", color=c_within, markersize=8, zorder=3,
            markeredgecolor=surface, markeredgewidth=1.5, label="landed in the right territory (exact hits included)")
    for i, c in enumerate(cls):
        ax.text(within[i] + 2.2, i, f"{within[i]:.0f}%", color=tprim,
                fontsize=9.5, va="center", ha="left")
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{c}   n={w[c]['n']:,}" for c in cls], color=tprim, fontsize=10)
    ax.set_ylim(len(cls) - 0.5, -0.5)
    ax.set_xlim(-2, 100)
    ax.set_xlabel("percentage of that class's records (%)", color=tsec, fontsize=9.5)
    style(ax, mode)
    fig.suptitle("The models reach the right territory far more often than the right label.",
                 color=tprim, fontsize=14, x=0.008, y=0.985, ha="left", fontweight="bold")
    fig.text(0.008, 0.90,
             "GE 12SL features, random forest. The diamond counts every record placed anywhere in "
             "its own infarct territory, so it includes\nthe exact hits. LMI and PMI are each their own "
             "territory, with nothing to be absorbed into, so their two markers coincide.",
             color=tsec, fontsize=9, ha="left", va="top")
    leg = ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    for t in leg.get_texts():
        t.set_color(tprim)
    fig.tight_layout(rect=[0, 0, 1, 0.872])
    out = os.path.join(FIG, f"territory_{mode}.png")
    fig.savefig(out, dpi=200, facecolor=surface)
    plt.close(fig)
    print("wrote", out)


def main():
    global LEVELS
    lp = os.path.join(RES, "localisation_levels.json")
    LEVELS = json.load(open(lp)) if os.path.exists(lp) else None
    if LEVELS is None:
        print("localisation_levels.json absent - run src/localisation_levels.py first")
    res = json.load(open(os.path.join(RES, "results.json")))
    for mode in ("light", "dark"):
        fig_main(res, mode)
    cpath = os.path.join(RES, "confusion.json")
    if os.path.exists(cpath):
        conf = json.load(open(cpath))
        if "within_territory" in conf:
            for mode in ("light", "dark"):
                fig_territory(conf, mode)
        else:
            print("confusion.json predates within_territory - re-run confusion.py")
    else:
        print("confusion.json absent - skipped figure 2")


if __name__ == "__main__":
    main()
