import json

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.decomposition import PCA

from ml4fg import folds as F
from ml4fg.paths import PROCESSED, RESULTS
from ml4fg.pbmc import lognorm
from ml4fg.tfs import load_tf_list

rna = ad.read_h5ad(PROCESSED / "rna.h5ad")
atac = ad.read_h5ad(PROCESSED / "atac.h5ad")
assert (rna.obs_names == atac.obs_names).all()

with h5py.File(PROCESSED / "sequences.h5", "r") as f:
    regions = pd.DataFrame({c: f[c][:].astype(str) if f[c].dtype.kind == "S" else f[c][:] for c in ["peak", "chrom", "wstart", "wend", "atac_index"]})
regions["split"] = F.region_split(regions["chrom"])
regions.to_csv(PROCESSED / "regions.tsv.gz", sep="\t", index=False)
atac_bin = atac.X.tocsc()[:, regions["atac_index"].values].tocsr().astype(np.float32)

tfs = load_tf_list(RESULTS / "tf_list_pbmc.tsv")
counts = rna.X.tocsr()
tf_counts = counts[:, rna.var_names.get_indexer(tfs)].tocsr()
rna_total = np.asarray(counts.sum(1)).ravel()
lg = lognorm(rna)
cell_type = rna.obs["cell_type"].astype(str).values
coarse = rna.obs["coarse_type"].astype(str).values
predicted_coarse = rna.obs["low_predicted_coarse"].astype(str).values

summary = {
    "regions": {s: int(n) for s, n in regions["split"].value_counts().sort_index().items()},
    "seeds": {"split": F.SPLIT_SEED, "pca": F.PCA_SEED, "kmeans": F.KMEANS_SEED, "kmeans_n_init": F.KMEANS_N_INIT},
    "folds": {},
}
untrained_rows = []
for k, lineage in F.FOLDS.items():
    heldout = coarse == lineage
    excluded = (predicted_coarse == lineage) & ~heldout
    split = F.split_cells(cell_type, heldout, excluded)
    train = split == "train"

    hvg = sc.pp.highly_variable_genes(lg[train].copy(), n_top_genes=2000, inplace=False)["highly_variable"].values
    X = lg.X[:, hvg].toarray()
    pca = PCA(n_components=30, svd_solver="arpack", random_state=F.PCA_SEED).fit(X[train])
    pcs = pca.transform(X).astype(np.float32)

    groups = pd.DataFrame({"split": split, "cell_type": cell_type})
    labels, mc_obs = F.assign_metacells(pcs, groups)
    M = F.membership(labels, len(mc_obs))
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
            "pca": {"hvg": lg.var_names[hvg].tolist(), "mean": pca.mean_, "components": pca.components_},
        },
    )

    train_members = (labels >= 0) & train
    untrained = F.untrained_tfs(tf_counts, tfs, train_members)
    untrained_rows += [{"fold": k, "heldout_lineage": lineage, "tf": t} for t in untrained]

    cells = pd.DataFrame(
        {"cell_type": cell_type, "coarse_type": coarse, "split": split, "heldout": heldout, "metacell": [f"mc{i}" if i >= 0 else "" for i in labels]},
        index=rna.obs_names,
    )
    dropped = groups[(labels < 0) & ~excluded].groupby(["split", "cell_type"]).size()
    info = {
        "fold": k,
        "heldout_lineage": lineage,
        "heldout_fine_types": sorted(set(cell_type[heldout])),
        "cells": {s: int((split == s).sum()) for s in ["train", "val", "test"]},
        "heldout_cells": int(heldout.sum()),
        "excluded_predicted_heldout_class": int(excluded.sum()),
        "excluded_by_cell_type": {t: int(n) for t, n in pd.Series(cell_type[excluded]).value_counts().sort_index().items()},
        "metacells": {s: int((mc_obs.split == s).sum()) for s in ["train", "val", "test"]},
        "heldout_metacells": int(mc_obs.heldout.sum()),
        "dropped_types": {s: {t: int(n) for (sp_, t), n in dropped.items() if sp_ == s} for s in ["train", "val", "test"]},
        "metacell_size": {"min": int(n_cells.min()), "median": float(np.median(n_cells)), "p90": float(np.percentile(n_cells, 90)), "max": int(n_cells.max())},
        "training_cells_in_metacells": int(train_members.sum()),
        "untrained_tfs": untrained,
        "pca_explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
        "seeds": summary["seeds"],
    }
    d = F.fold_dir(k)
    d.mkdir(parents=True, exist_ok=True)
    cells.to_csv(d / "cells.tsv.gz", sep="\t", index_label="barcode")
    mc.write_h5ad(d / "metacells.h5ad", compression="gzip")
    (d / "fold.json").write_text(json.dumps(info, indent=1) + "\n")
    summary["folds"][k] = {key: v for key, v in info.items() if key not in ("untrained_tfs", "seeds")} | {"untrained_tfs": len(untrained)}
    print(json.dumps(summary["folds"][k], indent=1))

pd.DataFrame(untrained_rows).to_csv(RESULTS / "untrained_tfs.tsv", sep="\t", index=False)
(RESULTS / "folds.json").write_text(json.dumps(summary, indent=1) + "\n")
