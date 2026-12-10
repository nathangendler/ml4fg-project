import json

import anndata as ad
import h5py
import numpy as np
import pandas as pd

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
lg = lognorm(rna)

summary = {
    "regions": {s: int(n) for s, n in regions["split"].value_counts().sort_index().items()},
    "seeds": F.SEEDS,
    "folds": {},
}
untrained_rows = []
for k, lineage in F.FOLDS.items():
    cells, mc, info = F.build_fold(k, rna, lg, atac_bin, regions, tfs)
    untrained = info["untrained_tfs"]
    untrained_rows += [{"fold": k, "heldout_lineage": lineage, "tf": t} for t in untrained]
    F.write_fold(F.fold_dir(k), cells, mc, info)
    summary["folds"][k] = {key: v for key, v in info.items() if key not in ("untrained_tfs", "seeds")} | {"untrained_tfs": len(untrained)}
    print(json.dumps(summary["folds"][k], indent=1))

pd.DataFrame(untrained_rows).to_csv(RESULTS / "untrained_tfs.tsv", sep="\t", index=False)
(RESULTS / "folds.json").write_text(json.dumps(summary, indent=1) + "\n")
