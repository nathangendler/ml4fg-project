import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


def build_fold(unit_rows, cell_profiles, chroms, pcs=None, seed=0):
    """A fold in the layout of `ml4fg.folds.load_fold`, plus a per-cell ATAC AnnData whose cells and peaks are
    shuffled relative to the fold, so code must map them through barcodes and `atac_index`.

    unit_rows: dicts with split, cell_type, heldout; cell_profiles: one (cells, regions) 0/1 array per unit."""
    rng = np.random.default_rng(seed)
    barcodes, cell_rows, counts = [], [], []
    for u, (row, prof) in enumerate(zip(unit_rows, cell_profiles)):
        for i in range(len(prof)):
            barcodes.append(f"u{u}c{i}")
            cell_rows.append({"cell_type": row["cell_type"], "coarse_type": row["cell_type"], "split": row["split"], "heldout": row["heldout"], "metacell": f"mc{u}"})
        counts.append(prof.sum(0))
    cells = pd.DataFrame(cell_rows, index=pd.Index(barcodes, name="barcode"))
    obs = pd.DataFrame(unit_rows, index=[f"mc{u}" for u in range(len(unit_rows))])
    obs["coarse_type"] = obs["cell_type"]
    obs["n_cells"] = [len(p) for p in cell_profiles]
    obs["rna_total"] = 1.0
    pcs = rng.normal(size=(len(unit_rows), 3)) if pcs is None else np.asarray(pcs, float)
    mc = ad.AnnData(X=sp.csr_matrix(np.vstack(counts).astype(np.int32)), obs=obs, obsm={"X_pca": pcs.astype(np.float32)})
    n_regions = len(chroms)
    atac_order = rng.permutation(n_regions)
    regions = pd.DataFrame({"peak": [f"p{j}" for j in range(n_regions)], "chrom": chroms,
                            "split": [{"chr8": "test", "chr9": "test", "chr16": "val"}.get(c, "train") for c in chroms],
                            "atac_index": np.argsort(atac_order)})
    X = np.vstack(cell_profiles)
    cell_order = rng.permutation(len(barcodes))
    atac = ad.AnnData(X=sp.csr_matrix(X[cell_order][:, atac_order].astype(np.uint8)), obs=pd.DataFrame(index=np.array(barcodes)[cell_order]))
    return {"cells": cells, "metacells": mc, "regions": regions}, atac
