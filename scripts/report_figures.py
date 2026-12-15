"""Final-report figures and the numbers they show, written to figures/report/.

The pilot, held-out and curve numbers come from the tracked v2 run reports and the frozen snapshot's score
tables. The data figure also reads the processed cells and the fold-1 v2 metacells on disk."""
import csv
import json
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

from ml4fg.folds import FOLDS
from ml4fg.paths import PROCESSED, ROOT, fold_root

REPORTS = ROOT / "results/phase7/pbmc-v2/pbmc"
SNAPSHOT = ROOT / "results/final/experiments/pbmc-v2/snapshots/final-2026-12-15"
OUT = ROOT / "figures/report"
MODELS = {"main_reg": ("Cross-attention", "#2a78d6"), "adaln_reg": ("adaLN", "#eb6834"),
          "xchrom_tf": ("XChrom + TF input", "#1baf7a")}
VARIANTS = {"v2-size30-plain": "30 cells, plain", "v2-size30-deviation": "30 cells, deviation",
            "v2-size10-deviation": "10 cells, deviation"}
CHOSEN = "v2-size30-plain"
TEST_GRID = "test_metacells_x_chr8_chr9"
CELL_TYPES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, FILL = "#0b0b0b", "#52514e", "#b5b3ad", "#e4e3df", "#eeede9"

plt.rcParams.update({
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False, "pdf.fonttype": 42,
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
        print("wrote", OUT / f"{name}.{ext}")
    plt.close(fig)


def checks(report):
    """A run's validation checks in order: cumulative training hours, validation BCE and per-region Pearson, and
    the 1-based check that was selected. XChrom reports count epochs, the transformers steps."""
    history = report["history"]
    key = next(iter(report["best"]))
    return {"hours": (np.cumsum([row.get("train_seconds", row.get("seconds")) for row in history]) / 3600).tolist(),
            "val_bce": [row["val_bce"] for row in history],
            "val_pearson": [row["val_pearson"] for row in history],
            "selected_check": [row[key] for row in history].index(report["best"][key]) + 1,
            "checks": len(history)}


def read_report(reports, fold, model, variant):
    return json.loads((Path(reports) / f"fold{fold}" / model / variant / "seed0.json").read_text())


def pilot_numbers(reports):
    """Validation per-region Pearson at each fold-1 pilot run's selected checkpoint, with each variant's mean."""
    out = {}
    for variant, label in VARIANTS.items():
        row = {}
        for model, (name, _) in MODELS.items():
            run = checks(read_report(reports, 1, model, variant))
            row[name] = run["val_pearson"][run["selected_check"] - 1]
        out[label] = row | {"mean": float(np.mean(list(row.values())))}
    return {"chosen": VARIANTS[CHOSEN], "validation_pearson": out}


def curve_numbers(reports):
    """Validation BCE at every check of the chosen variant's runs, by held-out lineage, with the fold's
    region-mean baseline BCE."""
    out = {}
    for fold, lineage in FOLDS.items():
        runs, baselines = {}, set()
        for model, (name, _) in MODELS.items():
            report = read_report(reports, fold, model, CHOSEN)
            run = checks(report)
            runs[name] = {k: run[k] for k in ("hours", "val_bce", "selected_check", "checks")}
            baselines.add(report["validation_baseline_bce"])
        assert len(baselines) == 1, f"fold {fold} runs disagree on the region-mean baseline"
        out[lineage] = {"region_mean_bce": baselines.pop(), "runs": runs}
    return out


def read_tsv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def heldout_numbers(snapshot):
    """Test-chromosome scores of the chosen variant's runs, by held-out lineage. `seen` and `heldout` are the
    mean per-region Pearson over all regions within that stratum (scores.tsv and heldout_headline.tsv), `contrast`
    is the combined stratum's cross-fitted lineage contrast (heldout_headline.tsv), each with its noise ceiling."""
    out = {}
    for fold, lineage in FOLDS.items():
        directory = Path(snapshot) / "pbmc" / "size30" / f"fold{fold}"
        score = {(r["model"], r["stratum"], r["family"], r["region_subset"], r["metric"]): r["value"]
                 for r in read_tsv(directory / "scores.tsv") if r["grid"] == TEST_GRID}
        headline = {r["model"]: r for r in read_tsv(directory / "heldout_headline.tsv") if r["grid"] == TEST_GRID}
        names = {model: name for model, (name, _) in MODELS.items()}
        rows = {name: headline[f"{model}_s0_{CHOSEN}"] for model, name in names.items()}
        first, run = next(iter(rows.values())), f"{next(iter(MODELS))}/{CHOSEN}"
        out[lineage] = {
            "seen": {"n_metacells": int(score[run, "seen", "metrics", "all", "n_units"]),
                     "n_regions": int(score[run, "seen", "metrics", "all", "n_regions"]),
                     "pearson": {name: float(score[f"{model}/{CHOSEN}", "seen", "metrics", "all", "pearson_mean"])
                                 for model, name in names.items()},
                     "cell_type_mean": float(score["type_mean", "seen", "metrics", "all", "pearson_mean"]),
                     "ceiling": float(score[run, "seen", "ceilings", "all", "pearson_ceiling_mean"])},
            "contrast": {"values": {name: float(row["contrast"]) for name, row in rows.items()},
                         "ceiling": float(first["contrast_ceiling"])},
            "heldout": {"n_metacells": int(first["n_heldout_units"]),
                        "pearson": {name: float(row["pearson"]) for name, row in rows.items()},
                        "ceiling": float(first["pearson_ceiling"])},
        }
    return out


def model_handles():
    return [Patch(color=color, label=name) for name, color in MODELS.values()]


def grouped_bars(ax, groups, values, horizontal=False):
    """One bar per model within each group, from `values[group][model name]`. Groups sit at 0, 1, 2, ..."""
    width = 0.26
    for g, group in enumerate(groups):
        for i, (name, color) in enumerate(MODELS.values()):
            (ax.barh if horizontal else ax.bar)(g + (i - 1) * width, values[group][name], width * 0.92, color=color)
    axis = "y" if horizontal else "x"
    (ax.set_yticks if horizontal else ax.set_xticks)(range(len(groups)), groups)
    ax.tick_params(axis=axis, length=0)
    ax.grid(axis=axis, visible=False)


def pilot(numbers):
    scores = numbers["validation_pearson"]
    variants = list(scores)
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    grouped_bars(ax, variants, scores)
    for x, variant in enumerate(variants):
        mean = scores[variant]["mean"]
        ax.hlines(mean, x - 0.42, x + 0.42, color=INK, linewidth=1.2)
        ax.text(x + 0.44, mean, f"{mean:.2f}", va="center", ha="left", fontsize=7)
    chosen = variants.index(numbers["chosen"])
    ax.axvspan(chosen - 0.5, chosen + 0.5, color=FILL, zorder=0)
    ax.text(chosen, 0.49, "chosen", ha="center", va="top", fontweight="bold")
    ax.set_xticks(range(len(variants)), [v.replace(", ", ",\n") for v in variants])
    ax.set_xlim(-0.5, len(variants) - 0.35)
    ax.set_ylim(0, 0.5)
    ax.set_ylabel("Validation per-region Pearson")
    ax.legend(handles=model_handles() + [Line2D([], [], color=INK, linewidth=1.2, label="Mean of the three")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.2, handlelength=1.2)
    save(fig, "pilot")


def heldout(numbers):
    lineages = list(numbers)
    panels = [("a  Seen cell types", "Per-region Pearson", "seen", "pearson", (-0.1, 0.62)),
              ("b  Held-out vs seen", "Lineage contrast", "contrast", "values", (-0.1, 1.05)),
              ("c  Within held-out", "Per-region Pearson", "heldout", "pearson", (-0.1, 0.62))]
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.1), sharey=True)
    for ax, (title, xlabel, block, field, limits) in zip(axes, panels):
        grouped_bars(ax, lineages, {lineage: numbers[lineage][block][field] for lineage in lineages}, horizontal=True)
        for y, lineage in enumerate(lineages):
            ax.vlines(numbers[lineage][block]["ceiling"], y - 0.42, y + 0.42, color=INK, linewidth=1.2, linestyle=(0, (2, 1.5)))
            if block == "seen":
                ax.vlines(numbers[lineage][block]["cell_type_mean"], y - 0.42, y + 0.42, color=INK2, linewidth=1.2)
        ax.axvline(0, color=INK2, linewidth=0.6)
        ax.set_xlim(limits)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontweight="bold")
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Held-out lineage")
    fig.legend(handles=model_handles() + [
        Line2D([], [], color=INK2, linewidth=1.2, label="Cell-type mean (oracle)"),
        Line2D([], [], color=INK, linewidth=1.2, linestyle=(0, (2, 1.5)), label="Noise ceiling")],
        loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=5, columnspacing=1.2, handlelength=1.4)
    fig.tight_layout(w_pad=1.0)
    save(fig, "heldout")


def curves(numbers):
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.1), sharex=True, sharey=True)
    for ax, (lineage, fold) in zip(axes, numbers.items()):
        ax.axhline(fold["region_mean_bce"], color=INK, linewidth=1.0, linestyle=(0, (3, 2)))
        for (name, color) in MODELS.values():
            run = fold["runs"][name]
            ax.plot(run["hours"], run["val_bce"], color=color, linewidth=1.3, marker="o", markersize=2.2)
            best = run["selected_check"] - 1
            ax.plot(run["hours"][best], run["val_bce"][best], marker="o", markersize=5.5, color=color,
                    markeredgecolor="white", markeredgewidth=0.8)
        ax.set_xscale("log")
        ax.set_xticks([0.1, 1, 7.4], ["0.1", "1", "7.4"])
        ax.set_xticks([], minor=True)
        ax.set_title(f"{lineage} held out", loc="left")
        ax.set_xlabel("Training hours (log scale)")
    axes[0].set_ylabel("Validation BCE")
    fig.legend(handles=[Line2D([], [], color=color, linewidth=1.3, marker="o", markersize=2.2, label=name)
                        for name, color in MODELS.values()] + [
        Line2D([], [], color=INK2, linewidth=0, marker="o", markersize=5.5, label="Selected checkpoint"),
        Line2D([], [], color=INK, linewidth=1.0, linestyle=(0, (3, 2)), label="Region mean")],
        loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=5, columnspacing=1.0, handlelength=1.4)
    fig.tight_layout(w_pad=0.8)
    save(fig, "curves")


def data():
    """Cells by type, per-region openness over fold 1's training cells, and metacell openness at both sizes."""
    rna = ad.read_h5ad(PROCESSED / "rna.h5ad", backed="r")
    xy, coarse = rna.obsm["X_umap"], rna.obs["coarse_type"].astype(str).values
    numbers = {"heldout_lineage": FOLDS[1], "cells": {}, "metacell_openness": {}}
    with plt.rc_context({"xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7}):
        fig = plt.figure(figsize=(4.7, 4.9))
        grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.75, wspace=0.5)
        ax = fig.add_subplot(grid[0, :])
        for color, (cell_type, n) in zip(CELL_TYPES, rna.obs["coarse_type"].value_counts().items()):
            m = coarse == cell_type
            ax.scatter(xy[m, 0], xy[m, 1], s=1, color=color, label=f"{cell_type} ({n:,})", rasterized=True, linewidths=0)
            numbers["cells"][cell_type] = int(n)
        offsets = {"B cells": (-62, -4), "Monocytes": (55, -28), "ILC": (-58, 8)}
        for lineage in FOLDS.values():
            ax.annotate(f"{lineage},\nheld out in one fold", np.median(xy[coarse == lineage], axis=0),
                        xytext=offsets[lineage], textcoords="offset points", ha="center", va="center", fontsize=7,
                        fontweight="bold", arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.6})
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.legend(markerscale=4, loc="center left", bbox_to_anchor=(1, 0.5), title="Cell type (cells)", title_fontsize=7, alignment="left")

        ax_b = fig.add_subplot(grid[1, 0])
        ax_c = fig.add_subplot(grid[1, 1])
        centers = np.round(np.arange(0, 1.01, 0.1), 1)
        for i, (size, color) in enumerate([(30, INK2), (10, MUTED)]):
            mc = ad.read_h5ad(fold_root("v2", size, 1) / "metacells.h5ad")
            mc = mc[mc.obs["split"] == "train"]
            n_cells = mc.obs["n_cells"].values
            if size == 30:
                frac = np.asarray(mc.X.sum(0)).ravel() / n_cells.sum()
                ax_b.hist(frac, bins=np.linspace(0, frac.max(), 50), color=INK2, edgecolor="white", linewidth=0.3)
                numbers |= {"regions": len(frac), "training_cells": int(n_cells.sum()),
                            "region_open_fraction": {"min": float(frac.min()), "median": float(np.median(frac)), "max": float(frac.max())}}
            values = mc.X.multiply(1.0 / n_cells[:, None]).tocsr().data
            hist = np.histogram(values, np.append(centers - 0.05, 1.05))[0]
            hist[0] += mc.n_obs * mc.n_vars - len(values)
            share = hist / (mc.n_obs * mc.n_vars)
            ax_c.bar(centers + (i - 0.5) * 0.04, share, width=0.04, color=color, label=f"About {size} cells ({mc.n_obs} metacells)")
            numbers["metacell_openness"][f"{size} cells"] = {
                "training_metacells": mc.n_obs, "share_never_open": 1 - len(values) / (mc.n_obs * mc.n_vars),
                "share_in_bin": dict(zip(map(str, centers), share.tolist()))}
        ax_b.set_yscale("log")
        ax_b.set_xlabel("Fraction of training cells\nwith region open")
        ax_b.set_ylabel(f"Regions (of {numbers['regions']:,})")
        ax_c.set_yscale("log")
        ax_c.set_xticks(centers[::2])
        ax_c.set_xlabel("Fraction of metacell's cells open")
        ax_c.set_ylabel("Metacell-region pairs (share)")
        ax_c.legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2, handlelength=1, title="Training metacells", title_fontsize=7, alignment="left")
        for a, letter in [(ax, "a"), (ax_b, "b"), (ax_c, "c")]:
            a.text(-0.02 if a is ax else -0.32, 1.02 if a is ax else 1.3, letter, transform=a.transAxes, fontsize=10, fontweight="bold", va="bottom")
        save(fig, "data")
    return numbers


def overview():
    """The cartoon: the task, the three ways TF expression enters, and what is held out. Units are inches."""
    width, height = 5.5, 2.75
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")

    def box(x, y, w, h, color=FILL, edge="none", **kw):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", facecolor=color, edgecolor=edge, linewidth=0.8, **kw))

    def arrow(start, end, color=INK2, width=0.9):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, color=color, linewidth=width, shrinkA=0, shrinkB=0))

    def text(x, y, s, **kw):
        ax.text(x, y, s, **({"ha": "center", "va": "center", "fontsize": 8} | kw))

    def title(x, letter, s):
        text(x, 2.6, letter, ha="left", fontsize=10, fontweight="bold")
        text(x + 0.17, 2.6, s, ha="left", fontsize=9, fontweight="bold")

    def dna(x, y, w, n=7, h=0.11):
        for i in range(n):
            ax.add_patch(Rectangle((x + i * w / n, y), w / n * 0.86, h, facecolor=MUTED, edgecolor="none"))

    def tfs(x, y, heights, color, w=0.09):
        for i, value in enumerate(heights):
            ax.add_patch(Rectangle((x + i * w * 1.3, y), w, value, facecolor=color, edgecolor="none"))

    title(0.05, "a", "Task")
    text(0.78, 2.3, "DNA region, 1,344 bp")
    dna(0.18, 2.07, 1.2, n=12)
    text(0.78, 1.83, "+ TF expression\nof a cell group", linespacing=1.1)
    tfs(0.36, 1.3, [0.3, 0.12, 0.22, 0.05, 0.28, 0.16, 0.09], INK2)
    arrow((0.78, 1.22), (0.78, 1.02))
    box(0.38, 0.72, 0.8, 0.3)
    text(0.78, 0.87, "model")
    arrow((0.78, 0.72), (0.78, 0.52))
    text(0.78, 0.3, "fraction of cells with\nthe region open", linespacing=1.1)

    title(1.62, "b", "How TF expression enters")
    captions = ["DNA tokens attend to\none token per TF", "one TF summary scales\nand shifts every layer",
                "DNA and TFs meet\nonce, at the end"]
    for y, (name, color), caption in zip((1.78, 1.0, 0.22), MODELS.values(), captions):
        box(1.62, y, 2.28, 0.66, color="white", edge=color)
        text(1.7, y + 0.5, name, ha="left", fontsize=9, fontweight="bold")
        text(1.7, y + 0.22, caption, ha="left", color=INK2, linespacing=1.1)
    cross, adaln, xchrom = (color for _, color in MODELS.values())
    x0 = 3.14
    dna(x0, 1.86, 0.68, n=6)
    for cx in x0 + 0.07 + 0.18 * np.arange(4):
        for i in (1, 4):
            ax.plot([x0 + (i + 0.43) * 0.68 / 6, cx], [1.97, 2.26], color=cross, linewidth=0.6, alpha=0.8, zorder=1)
        ax.add_patch(Circle((cx, 2.26), 0.055, facecolor=cross, edgecolor="white", linewidth=0.6, zorder=2))
    text(x0 - 0.04, 2.26, "TFs", ha="right", fontsize=7, color=INK2)
    text(x0 - 0.04, 1.915, "DNA", ha="right", fontsize=7, color=INK2)
    for i in range(3):
        box(x0 + 0.26, 1.06 + i * 0.19, 0.42, 0.13, color=MUTED)
        arrow((x0 + 0.08, 1.315), (x0 + 0.26, 1.125 + i * 0.19), color=adaln, width=0.7)
        text(x0 + 0.47, 1.12 + i * 0.19, "layer", fontsize=6)
    ax.add_patch(Circle((x0 + 0.05, 1.315), 0.07, facecolor=adaln, edgecolor="white", linewidth=0.6, zorder=2))
    text(x0 + 0.05, 1.17, "TFs", fontsize=7, color=INK2)
    for y, color, label in [(0.6, MUTED, "DNA"), (0.36, xchrom, "TFs")]:
        box(x0, y, 0.4, 0.13, color=color)
        text(x0 + 0.2, y + 0.06, label, fontsize=6)
        arrow((x0 + 0.4, y + 0.065), (x0 + 0.56, 0.545 + (y - 0.48) * 0.25), width=0.7)
    ax.add_patch(Circle((x0 + 0.62, 0.545), 0.07, facecolor="white", edgecolor=INK2, linewidth=0.8, zorder=2))
    text(x0 + 0.62, 0.54, "\u00d7", zorder=3)

    title(4.07, "c", "Held out")
    gx, gy, cell, n_rows, n_cols = 4.24, 1.1, 0.14, 6, 5
    for r in range(n_rows):
        for c in range(n_cols):
            held = r == 1 or c in (2, 3)
            ax.add_patch(Rectangle((gx + c * cell, gy + r * cell), cell * 0.9, cell * 0.9, facecolor=INK2 if held else FILL, edgecolor="none"))
    text(gx + n_cols * cell / 2, gy + n_rows * cell + 0.3, "DNA regions")
    text(gx + 3 * cell, gy + n_rows * cell + 0.1, "chr8, chr9")
    text(gx - 0.1, gy + n_rows * cell / 2, "cell groups", rotation=90)
    text(gx + n_cols * cell + 0.04, gy + 1.45 * cell, "one\nlineage", ha="left", linespacing=1.0)
    text(4.07, 0.7, "One lineage per fold:", ha="left", color=INK2)
    text(4.07, 0.42, "B cells, Monocytes\nor ILC", ha="left", fontweight="bold", linespacing=1.1)
    save(fig, "overview")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    numbers = {"pilot": pilot_numbers(REPORTS), "heldout": heldout_numbers(SNAPSHOT), "curves": curve_numbers(REPORTS)}
    overview()
    numbers["data"] = data()
    pilot(numbers["pilot"])
    heldout(numbers["heldout"])
    curves(numbers["curves"])
    text = json.dumps(numbers, indent=2, allow_nan=False) + "\n"
    (OUT / "numbers.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
