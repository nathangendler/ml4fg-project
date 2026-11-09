import json
import sys

import anndata as ad
import celltypist
import numpy as np
import pandas as pd
import scanpy as sc
from celltypist import models

from ml4fg.manifest import verified
from ml4fg.paths import PROCESSED, RESULTS
from ml4fg.pbmc import HELDOUT_LINEAGES, LABEL_MARKERS, MIN_LABEL_CELLS, coarse_map, lognorm

LOW = str(verified("data/raw/Immune_All_Low.pkl"))
HIGH = str(verified("data/raw/Immune_All_High.pkl"))
COARSE = coarse_map(verified("data/raw/celltypist_immune_hierarchy.xlsx"))

rna = ad.read_h5ad(PROCESSED / "rna_retained.h5ad")
lg = lognorm(rna)

info = {}
for path in (LOW, HIGH):
    m = models.Model.load(path)
    assert set(m.cell_types) <= set(COARSE.index if path == LOW else COARSE.values)
    info[path.rsplit("/", 1)[-1]] = {"version": m.description["version"], "date": m.description["date"]}

low = celltypist.annotate(ad.AnnData(X=lg.X.copy(), obs=pd.DataFrame(index=lg.obs_names), var=pd.DataFrame(index=lg.var_names)), model=LOW, majority_voting=True)
over = low.predicted_labels["over_clustering"].astype(str).values
high = celltypist.annotate(
    ad.AnnData(X=lg.X.copy(), obs=pd.DataFrame(index=lg.obs_names), var=pd.DataFrame(index=lg.var_names)),
    model=HIGH, majority_voting=True, over_clustering=over,
)
fine = low.predicted_labels["majority_voting"].astype(str).values
high_cell = high.predicted_labels["majority_voting"].astype(str).values
low_cell = low.predicted_labels["predicted_labels"].astype(str).values
coarse = COARSE.loc[fine].values

rna.obs["cell_type"] = pd.Categorical(fine)
rna.obs["coarse_type"] = pd.Categorical(coarse)
rna.obs["low_predicted"] = low_cell
rna.obs["low_predicted_coarse"] = COARSE.loc[low_cell].values
rna.obs["high_majority"] = high_cell
rna.obs["over_clustering"] = over

work = lg.copy()
sc.pp.highly_variable_genes(work, n_top_genes=2000)
sc.pp.pca(work, n_comps=30, mask_var="highly_variable", random_state=0)
sc.pp.neighbors(work, random_state=0)
sc.tl.umap(work, random_state=0)
rna.obsm["X_umap"] = work.obsm["X_umap"]
rna.write_h5ad(PROCESSED / "rna.h5ad", compression="gzip")

counts = (
    rna.obs.groupby(["coarse_type", "cell_type"], observed=True).size().rename("n_cells").reset_index()
    .sort_values(["coarse_type", "n_cells"], ascending=[True, False])
)
counts.to_csv(RESULTS / "cell_labels.tsv", sep="\t", index=False)

big = counts.loc[counts.n_cells >= MIN_LABEL_CELLS, "cell_type"]
means = pd.DataFrame(
    {g: pd.Series(np.asarray(lg[:, g].X.todense()).ravel()).groupby(fine).mean() for g in LABEL_MARKERS}
).loc[big]
means.round(3).to_csv(RESULTS / "marker_means_by_label.tsv", sep="\t", index_label="cell_type")

coarse_counts = rna.obs["coarse_type"].value_counts()
summary = {
    "models": info,
    "cells": int(rna.n_obs),
    "fine_labels": int(rna.obs.cell_type.nunique()),
    "coarse_labels": int(rna.obs.coarse_type.nunique()),
    "over_clusters": int(len(set(over))),
    "coarse_agrees_with_high_majority_vote": float((coarse == high_cell).mean()),
    "heldout_lineage_cells": {k: int(coarse_counts.get(k, 0)) for k in HELDOUT_LINEAGES},
    "plasma_cells": int((rna.obs.cell_type == "Plasma cells").sum()),
    "marker_peak_label": {g: means[g].idxmax() for g in LABEL_MARKERS},
    "min_label_cells_for_marker_peak": MIN_LABEL_CELLS,
}
(RESULTS / "labels.json").write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps(summary, indent=1))
print(counts.to_string(index=False))
small = {k: v for k, v in summary["heldout_lineage_cells"].items() if v < 300}
if small:
    sys.exit(f"STOP: held-out lineages under 300 cells after doublet removal: {small}. Owner decision.")
