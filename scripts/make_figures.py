import json

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml4fg.folds import FOLDS, load_fold
from ml4fg.paths import FIGURES, PROCESSED, RESULTS
from ml4fg.pbmc import LABEL_MARKERS, lognorm
from ml4fg.tfs import load_tf_list

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQUENTIAL = ["#e8eef6", "#9ec5f4", "#5598e7", "#256abf", "#0d366b"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
})
FIGURES.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=150)
    plt.close(fig)
    print("wrote", FIGURES / name)


def counts_after_filters():
    qc = json.loads((RESULTS / "qc.json").read_text())
    after_scrublet = qc["cells_qc"] - qc["scrublet"]["removed"]
    cells = [("Raw barcodes", qc["cells_raw"]), ("QC", qc["cells_qc"]), ("Minus Scrublet", after_scrublet), ("Minus cluster rule", qc["cells_retained"])]
    peaks = [("Raw peaks", qc["peaks_raw"]), ("Autosomal", qc["peaks_autosomal"]), ("Open in >= 1%", qc["peaks_kept"])]
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.6))
    for ax, rows, title in [(axes[0], cells, "Cells after each filter"), (axes[1], peaks, "Peaks after each filter")]:
        labels, values = zip(*rows)
        y = np.arange(len(rows))[::-1]
        ax.barh(y, values, height=0.6, color=SERIES[0])
        ax.set_yticks(y, labels)
        for yi, v in zip(y, values):
            ax.text(v, yi, f" {v:,}", va="center", color=INK2)
        ax.set_xlim(0, max(values) * 1.25)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    save(fig, "counts_after_filters.png")


def sparsity(rna, atac):
    gene_frac = np.diff(rna.X.tocsr().indptr) / rna.n_vars
    peak_frac = np.diff(atac.X.tocsr().indptr) / atac.n_vars
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.6))
    for ax, v, title, label in [
        (axes[0], gene_frac, f"RNA, {gene_frac.mean():.1%} of matrix nonzero", "Fraction of genes with >= 1 UMI"),
        (axes[1], peak_frac, f"ATAC (kept peaks), {peak_frac.mean():.1%} of matrix nonzero", "Fraction of peaks open"),
    ]:
        ax.hist(v, bins=60, color=SERIES[0], edgecolor=SURFACE, linewidth=0.5)
        ax.set_xlabel(label)
        ax.set_ylabel("Cells")
        ax.set_title(title, loc="left")
    save(fig, "sparsity.png")


def umap(rna):
    xy = rna.obsm["X_umap"]
    coarse = rna.obs["coarse_type"].astype(str).values
    order = rna.obs["coarse_type"].value_counts().index.tolist()
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for i, c in enumerate(order):
        m = coarse == c
        ax.scatter(xy[m, 0], xy[m, 1], s=2, color=SERIES[i], label=f"{c} ({m.sum():,})", rasterized=True, linewidths=0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("Retained cells by coarse CellTypist label (Immune_All_High)", loc="left")
    ax.legend(markerscale=5, loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, "umap_cell_type.png")

    lg = lognorm(rna)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQUENTIAL)
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for ax, g in zip(axes.flat, LABEL_MARKERS):
        v = np.asarray(lg[:, g].X.todense()).ravel()
        o = np.argsort(v)
        sc_ = ax.scatter(xy[o, 0], xy[o, 1], c=v[o], s=1.5, cmap=cmap, rasterized=True, linewidths=0)
        ax.set_title(g, loc="left")
        fig.colorbar(sc_, ax=ax, shrink=0.7, label="log1p(CP10k)")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    ax = axes.flat[-1]
    ax.axis("off")
    ax.text(0, 0.5, "Markers checked in step 1.3.\nPeak label per marker:\n" + "\n".join(
        f"{g}: {lab}" for g, lab in json.loads((RESULTS / "labels.json").read_text())["marker_peak_label"].items()), va="center", color=INK2)
    save(fig, "umap_markers.png")


def metacell_sizes(folds):
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), sharey=True)
    for ax, (k, f) in zip(axes, folds.items()):
        n = f["metacells"].obs["n_cells"].values
        ax.hist(n, bins=np.arange(0, n.max() + 3, 3), color=SERIES[0], edgecolor=SURFACE, linewidth=0.5)
        ax.set_title(f"Fold {k}, {FOLDS[k]} held out\n{len(n)} metacells", loc="left")
        ax.set_xlabel("Cells per metacell")
    axes[0].set_ylabel("Metacells")
    save(fig, "metacell_sizes.png")


def tf_keys(rna, folds):
    tfs = load_tf_list(RESULTS / "tf_list_pbmc.tsv")
    per_cell = np.diff(rna[:, tfs].X.tocsr().indptr)
    per_mc = (folds[1]["metacells"].obsm["tf_counts"] > 0).sum(1)
    bins = np.arange(0, len(tfs) + 10, 8)
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.hist(per_cell, bins=bins, color=SERIES[0], alpha=0.85, density=True, label=f"Per cell (median {np.median(per_cell):.0f})")
    ax.hist(per_mc, bins=bins, color=SERIES[1], alpha=0.85, density=True, label=f"Per metacell, fold 1 (median {np.median(per_mc):.0f})")
    ax.set_xlabel(f"Expressed TFs (of {len(tfs)})")
    ax.set_ylabel("Density")
    ax.set_title("TF keys per cell vs per metacell", loc="left")
    ax.legend()
    save(fig, "tf_keys_cell_vs_metacell.png")


rna = ad.read_h5ad(PROCESSED / "rna.h5ad")
atac = ad.read_h5ad(PROCESSED / "atac.h5ad")
folds = {k: load_fold(k) for k in FOLDS}
counts_after_filters()
sparsity(rna, atac)
umap(rna)
metacell_sizes(folds)
tf_keys(rna, folds)
