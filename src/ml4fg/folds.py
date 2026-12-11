import json

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from ml4fg.paths import PROCESSED
from ml4fg.seqs import load_sequences
from ml4fg.tfs import tf_table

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
PEAK_MIN_FRACTION = 0.01
SEEDS = {"split": SPLIT_SEED, "pca": PCA_SEED, "kmeans": KMEANS_SEED, "kmeans_n_init": KMEANS_N_INIT}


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


def fold_split(obs: pd.DataFrame, lineage: str):
    """Cells of `lineage` are held out; other cells CellTypist's low model calls `lineage` are excluded.
    Returns (split, heldout, excluded) per cell."""
    heldout = obs["coarse_type"].astype(str).values == lineage
    excluded = (obs["low_predicted_coarse"].astype(str).values == lineage) & ~heldout
    return split_cells(obs["cell_type"].astype(str).values, heldout, excluded), heldout, excluded


def training_peaks(binary, chrom, train) -> np.ndarray:
    """Autosomal peaks open in at least PEAK_MIN_FRACTION of the training cells (binary: cells x peaks)."""
    from ml4fg.pbmc import AUTOSOMES  # pbmc imports scanpy, which the Modal images do not install
    frac = np.asarray(binary[np.where(train)[0]].mean(0)).ravel()
    return np.isin(chrom, AUTOSOMES) & (frac >= PEAK_MIN_FRACTION)


def training_tfs(rna, train, lambert: set[str], motifs: pd.DataFrame) -> pd.DataFrame:
    return tf_table(rna[np.where(train)[0]], lambert, motifs)


def n_metacells(n: int, size: int = METACELL_SIZE) -> int:
    return max(1, int(round(n / size)))


def assign_metacells(pcs: np.ndarray, groups: pd.DataFrame, seed: int = KMEANS_SEED, size: int = METACELL_SIZE):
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
        k = n_metacells(len(idx), size)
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


def fit_pca(lg: ad.AnnData, train: np.ndarray) -> dict:
    """2,000 HVGs and a 30-component PCA, both fit on training cells; the keys of metacells.uns["pca"] plus the
    explained variance recorded in fold.json."""
    import scanpy as sc  # the Modal images do not install scanpy; only the local data builder fits a PCA
    hvg = sc.pp.highly_variable_genes(lg[train].copy(), n_top_genes=2000, inplace=False)["highly_variable"].values
    pca = PCA(n_components=30, svd_solver="arpack", random_state=PCA_SEED).fit(lg.X[:, hvg].toarray()[train])
    return {"hvg": lg.var_names[hvg].tolist(), "mean": pca.mean_, "components": pca.components_,
            "explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum())}


def project(lg: ad.AnnData, pca: dict) -> np.ndarray:
    """PCA scores of every cell, computed as sklearn's PCA.transform does (project, then subtract the projected mean)."""
    X = lg.X[:, lg.var_names.get_indexer(pca["hvg"])].toarray()
    return (X @ pca["components"].T - pca["mean"].reshape(1, -1) @ pca["components"].T).astype(np.float32)


def build_fold(k: int, rna: ad.AnnData, lg: ad.AnnData, atac_bin: sp.csr_matrix, regions: pd.DataFrame, tfs: list[str],
               size: int = METACELL_SIZE, pca: dict | None = None):
    """Fold k's cell split, k-means metacells of about `size` cells on training-cell PCA scores, and metacell sums.
    rna: raw counts with labels; lg: its lognorm; atac_bin: cells x regions 0/1, `regions` order; pca: a stored
    `fit_pca` result to reuse instead of refitting. Returns (cells, metacells, info) in the layout `load_fold` reads."""
    lineage = FOLDS[k]
    cell_type = rna.obs["cell_type"].astype(str).values
    coarse = rna.obs["coarse_type"].astype(str).values
    split, heldout, excluded = fold_split(rna.obs, lineage)
    train = split == "train"
    counts = rna.X.tocsr()
    tf_counts = counts[:, rna.var_names.get_indexer(tfs)].tocsr()
    rna_total = np.asarray(counts.sum(1)).ravel()

    pca = fit_pca(lg, train) if pca is None else pca
    pcs = project(lg, pca)

    groups = pd.DataFrame({"split": split, "cell_type": cell_type})
    labels, mc_obs = assign_metacells(pcs, groups, size=size)
    M = membership(labels, len(mc_obs))
    n_cells = np.asarray(M.sum(1)).ravel().astype(int)
    mc_obs["coarse_type"] = mc_obs["cell_type"].map(dict(zip(cell_type, coarse)))
    mc_obs["heldout"] = mc_obs["coarse_type"] == lineage
    mc_obs["n_cells"] = n_cells
    mc_obs["rna_total"] = M @ rna_total
    mc_obs.index = [f"mc{i}" for i in range(len(mc_obs))]
    mc = ad.AnnData(
        X=sp.csr_matrix((M @ atac_bin).astype(np.int32)),
        obs=mc_obs,
        var=pd.DataFrame(index=regions["peak"].values),
        obsm={"tf_counts": (M @ tf_counts).toarray().astype(np.float32), "X_pca": (sp.diags(1 / n_cells) @ M @ pcs).astype(np.float32)},
        uns={
            "tfs": tfs, "fold": k, "heldout_lineage": lineage,
            "pca": {key: pca[key] for key in ("hvg", "mean", "components")},
        },
    )

    train_members = (labels >= 0) & train
    cells = pd.DataFrame(
        {"cell_type": cell_type, "coarse_type": coarse, "split": split, "heldout": heldout, "metacell": [f"mc{i}" if i >= 0 else "" for i in labels]},
        index=rna.obs_names,
    )
    dropped = groups[(labels < 0) & ~excluded].groupby(["split", "cell_type"]).size()
    info = {
        "fold": k,
        "heldout_lineage": lineage,
        "heldout_fine_types": sorted(set(cell_type[heldout])),
        "cells": {s: int((split == s).sum()) for s in SPLITS},
        "heldout_cells": int(heldout.sum()),
        "excluded_predicted_heldout_class": int(excluded.sum()),
        "excluded_by_cell_type": {t: int(n) for t, n in pd.Series(cell_type[excluded]).value_counts().sort_index().items()},
        "metacells": {s: int((mc_obs.split == s).sum()) for s in SPLITS},
        "heldout_metacells": int(mc_obs.heldout.sum()),
        "dropped_types": {s: {t: int(n) for (sp_, t), n in dropped.items() if sp_ == s} for s in SPLITS},
        "metacell_size": {"min": int(n_cells.min()), "median": float(np.median(n_cells)), "p90": float(np.percentile(n_cells, 90)), "max": int(n_cells.max())},
        "training_cells_in_metacells": int(train_members.sum()),
        "untrained_tfs": untrained_tfs(tf_counts, tfs, train_members),
        "pca_explained_variance_ratio_sum": pca["explained_variance_ratio_sum"],
        "seeds": SEEDS,
    }
    return cells, mc, info


def write_fold(d, cells: pd.DataFrame, mc: ad.AnnData, info: dict):
    d.mkdir(parents=True, exist_ok=True)
    cells.to_csv(d / "cells.tsv.gz", sep="\t", index_label="barcode")
    mc.write_h5ad(d / "metacells.h5ad", compression="gzip")
    (d / "fold.json").write_text(json.dumps(info, indent=1) + "\n")


def fold_dir(k: int):
    return PROCESSED / "folds" / f"fold{k}"


def load_fold(k: int, sequences: bool = True, root=None) -> dict:
    """cells: one row per retained cell (split "excluded" for cells in no split); metacells: AnnData with
    X = open-cell counts per region (columns in `regions` order), obs n_cells, obsm tf_counts (raw sums,
    columns uns['tfs']) and X_pca; sequences: one-hot (regions, 1344, 4) uint8, rows in `regions` order.
    root: a self-contained fold directory (`paths.fold_root`); None reads the v1 layout, whose regions and
    sequences are shared by all folds under PROCESSED."""
    d = root or fold_dir(k)
    shared = root or PROCESSED
    fold = {
        "info": json.loads((d / "fold.json").read_text()),
        "cells": pd.read_csv(d / "cells.tsv.gz", sep="\t", index_col="barcode"),
        "metacells": ad.read_h5ad(d / "metacells.h5ad"),
        "regions": load_regions(shared),
    }
    if sequences:
        fold["sequences"] = load_sequences(shared)
    return fold


def load_regions(directory=PROCESSED) -> pd.DataFrame:
    return pd.read_csv(directory / "regions.tsv.gz", sep="\t")


def fraction_open(mc: ad.AnnData) -> sp.csr_matrix:
    return sp.diags(1.0 / mc.obs["n_cells"].values) @ mc.X


def tf_cp10k(mc: ad.AnnData) -> np.ndarray:
    return mc.obsm["tf_counts"] / mc.obs["rna_total"].values[:, None] * 1e4
