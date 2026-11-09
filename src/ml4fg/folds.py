import json

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans

from ml4fg.paths import PROCESSED
from ml4fg.seqs import load_sequences

FOLDS = {1: "B cells", 2: "Monocytes", 3: "ILC"}
REGION_SPLIT = {"chr8": "test", "chr9": "test", "chr16": "val"}
CELL_FRACTIONS = {"val": 0.1, "test": 0.1}
SPLITS = ["train", "val", "test"]
SPLIT_SEED = 0
PCA_SEED = 0
KMEANS_SEED = 0
KMEANS_N_INIT = 3
METACELL_SIZE = 30
MIN_TYPE_CELLS = 15
UNTRAINED_DETECTION = 0.01


def region_split(chrom) -> np.ndarray:
    return np.array([REGION_SPLIT.get(c, "train") for c in chrom], dtype=object)


def split_cells(cell_type, heldout, excluded=None, seed: int = SPLIT_SEED) -> np.ndarray:
    """Held-out cells are all test, excluded cells are in no split; the rest split 80/10/10 within each cell type."""
    cell_type = np.asarray(cell_type)
    excluded = np.zeros(len(cell_type), bool) if excluded is None else np.asarray(excluded)
    assert not (heldout & excluded).any()
    split = np.full(len(cell_type), "train", dtype=object)
    split[heldout] = "test"
    split[excluded] = "excluded"
    rest = ~heldout & ~excluded
    rng = np.random.default_rng(seed)
    for t in sorted(set(cell_type[rest])):
        idx = rng.permutation(np.where((cell_type == t) & rest)[0])
        n_val = int(round(CELL_FRACTIONS["val"] * len(idx)))
        n_test = int(round(CELL_FRACTIONS["test"] * len(idx)))
        split[idx[:n_val]] = "val"
        split[idx[n_val : n_val + n_test]] = "test"
    return split


def n_metacells(n: int) -> int:
    return max(1, int(round(n / METACELL_SIZE)))


def assign_metacells(pcs: np.ndarray, groups: pd.DataFrame, seed: int = KMEANS_SEED):
    """k-means within each (split, cell_type) group; excluded cells and groups under MIN_TYPE_CELLS get -1.

    Returns per-cell metacell ids and one row per metacell with its split and cell type.
    """
    labels = np.full(len(groups), -1)
    rows = []
    index = groups.groupby(["split", "cell_type"]).indices
    for split, ctype in sorted(index):
        idx = index[split, ctype]
        if split == "excluded" or len(idx) < MIN_TYPE_CELLS:
            continue
        k = n_metacells(len(idx))
        lab = KMeans(n_clusters=k, n_init=KMEANS_N_INIT, random_state=seed).fit(pcs[idx]).labels_ if k > 1 else np.zeros(len(idx), int)
        labels[idx] = lab + len(rows)
        rows += [{"split": split, "cell_type": ctype} for _ in range(k)]
    return labels, pd.DataFrame(rows)


def membership(labels: np.ndarray, n_metacells: int) -> sp.csr_matrix:
    cells = np.where(labels >= 0)[0]
    return sp.csr_matrix((np.ones(len(cells), np.float32), (labels[cells], cells)), shape=(n_metacells, len(labels)))


def untrained_tfs(tf_counts, tfs, train_mask) -> list[str]:
    detection = np.asarray((tf_counts[train_mask] > 0).mean(0)).ravel()
    return [t for t, d in zip(tfs, detection) if d < UNTRAINED_DETECTION]


def fold_dir(k: int):
    return PROCESSED / "folds" / f"fold{k}"


def load_fold(k: int, sequences: bool = True) -> dict:
    """cells: one row per retained cell (split "excluded" for cells in no split); metacells: AnnData with
    X = open-cell counts per region (columns in `regions` order), obs n_cells, obsm tf_counts (raw sums,
    columns uns['tfs']) and X_pca; sequences: one-hot (regions, 1344, 4) uint8, rows in `regions` order."""
    d = fold_dir(k)
    fold = {
        "info": json.loads((d / "fold.json").read_text()),
        "cells": pd.read_csv(d / "cells.tsv.gz", sep="\t", index_col="barcode"),
        "metacells": ad.read_h5ad(d / "metacells.h5ad"),
        "regions": load_regions(),
    }
    if sequences:
        fold["sequences"] = load_sequences()
    return fold


def load_regions() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "regions.tsv.gz", sep="\t")


def fraction_open(mc: ad.AnnData) -> sp.csr_matrix:
    return sp.diags(1.0 / mc.obs["n_cells"].values) @ mc.X


def tf_cp10k(mc: ad.AnnData) -> np.ndarray:
    return mc.obsm["tf_counts"] / mc.obs["rna_total"].values[:, None] * 1e4
