import json

import anndata as ad

from ml4fg.paths import PROCESSED, RAW, RESULTS
from ml4fg.tfs import jaspar_motifs, lambert_tfs, tf_table

rna = ad.read_h5ad(PROCESSED / "rna.h5ad")
lam = lambert_tfs(RAW / "lambert_db.csv")
motifs = jaspar_motifs(RAW / "jaspar_human_p1.json")
table = tf_table(rna, lam, motifs)
table.round({"detection": 5}).to_csv(RESULTS / "tf_list_pbmc.tsv", sep="\t", index=False)
with_motif = lam & set(motifs.tf)
summary = {
    "cells": int(rna.n_obs),
    "lambert_tfs": len(lam),
    "lambert_with_jaspar_motif": len(with_motif),
    "lambert_with_motif_in_rna": len(with_motif & set(rna.var_names)),
    "tfs_final": len(table),
    "dimer_only": sorted(table.loc[table.dimer_only, "gene"]),
    "lineage_tfs_detection": {g: float(table.set_index("gene").detection.get(g, 0.0)) for g in ["SPI1", "CEBPA", "PAX5", "TBX21"]},
}
(RESULTS / "tfs.json").write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps(summary, indent=1))
