from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

MIXED_RULE_MARKERS = {"B": ["MS4A1", "CD79A"], "monocyte": ["CD14", "FCGR3A"], "T": ["CD3E", "CD3D"]}
AUTOSOMES = [f"chr{i}" for i in range(1, 23)]
HELDOUT_LINEAGES = ["B cells", "Monocytes", "ILC"]
LABEL_MARKERS = ["MS4A1", "CD3E", "CD8A", "NKG7", "CD14", "FCGR3A", "LILRA4"]
MIN_LABEL_CELLS = 20


def load_pbmc(path: Path):
    ad = sc.read_10x_h5(path, gex_only=False)
    ad.var_names_make_unique()
    ft = ad.var["feature_types"].values
    return ad[:, ft == "Gene Expression"].copy(), ad[:, ft == "Peaks"].copy()


def qc_mask(rna, atac) -> np.ndarray:
    mt = rna.var_names.str.startswith("MT-")
    counts = np.asarray(rna.X.sum(1)).ravel()
    genes = np.diff(rna.X.tocsr().indptr)
    pct_mt = 100 * np.asarray(rna.X[:, mt].sum(1)).ravel() / np.maximum(counts, 1)
    atac_counts = np.asarray(atac.X.sum(1)).ravel()
    return (genes >= 200) & (pct_mt < 20) & (atac_counts >= 1000)


def lognorm(rna):
    work = rna.copy()
    sc.pp.normalize_total(work, target_sum=1e4)
    sc.pp.log1p(work)
    return work


def leiden_clusters(rna) -> np.ndarray:
    """The clustering of bench/data_facts.py and the review probes, on raw counts of QC cells."""
    work = lognorm(rna)
    sc.pp.highly_variable_genes(work, n_top_genes=2000)
    sc.pp.pca(work, n_comps=30, mask_var="highly_variable", random_state=0)
    sc.pp.neighbors(work, random_state=0)
    sc.tl.leiden(work, resolution=1.0, random_state=0, flavor="igraph", n_iterations=2, directed=False)
    return work.obs["leiden"].astype(str).values


def detection_by_cluster(rna, clusters, genes) -> pd.DataFrame:
    X = rna[:, genes].X
    det = pd.DataFrame((X > 0).toarray() if sp.issparse(X) else X > 0, columns=genes)
    det["cluster"] = clusters
    return det.groupby("cluster").mean()


def mixed_clusters(det: pd.DataFrame) -> list[str]:
    on = pd.DataFrame({lin: (det[genes] > 0.5).any(axis=1) for lin, genes in MIXED_RULE_MARKERS.items()})
    return sorted(on.index[on.sum(axis=1) >= 2])


def scrublet_calls(counts, expected_doublet_rate: float, threshold: float, seed: int):
    """Returns doublet scores, calls at the fixed threshold, and Scrublet's automatic threshold for the record."""
    import scrublet

    scr = scrublet.Scrublet(counts, expected_doublet_rate=expected_doublet_rate, random_state=seed)
    scores, _ = scr.scrub_doublets(verbose=False)
    auto = float(scr.threshold_)
    calls = scr.call_doublets(threshold=threshold, verbose=False)
    return scores, calls, auto


def parse_peaks(names) -> pd.DataFrame:
    co = pd.Series(names).str.extract(r"^([^:]+):(\d+)-(\d+)$")
    return pd.DataFrame({"peak": list(names), "chrom": co[0].values, "start": co[1].astype(int).values, "end": co[2].astype(int).values})


def coarse_map(hierarchy_xlsx: Path) -> pd.Series:
    """CellTypist's Immune_All_Low -> Immune_All_High label hierarchy (Pan Immune CellTypist v2)."""
    h = pd.read_excel(hierarchy_xlsx)
    return h.set_index("Low-hierarchy cell types")["High-hierarchy cell types"]
