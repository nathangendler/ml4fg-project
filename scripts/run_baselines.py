"""Steps 2.2 and 2.3 on the validation grid of every PBMC fold. Step 4.3: no test-grid number is computed
before the primary endpoint is recorded, so test cells and test chromosomes are never scored here."""
import json
import math

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from ml4fg import baselines as B
from ml4fg import metrics as M
from ml4fg.folds import FOLDS, fraction_open, load_fold
from ml4fg.paths import PROCESSED, ROOT

OUT = ROOT / "results" / "phase2"
GRID = {"val_metacells_x_train_chroms": ("val", "train"), "train_metacells_x_chr16": ("train", "val")}


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


def rows(fold, cell, model, role, metrics):
    return [{"fold": fold, "grid_cell": cell, "model": model, "role": role, "region_set": s, "metric": m, "value": v}
            for s, d in metrics.items() for m, v in d.items()]


atac = ad.read_h5ad(PROCESSED / "atac.h5ad")
OUT.mkdir(parents=True, exist_ok=True)
csv = []
for k, lineage in FOLDS.items():
    fold = load_fold(k, sequences=False)
    mc, regions, cells = fold["metacells"], fold["regions"], fold["cells"]
    cell_atac = atac[cells.index].X.tocsc()[:, regions["atac_index"].values].tocsr()
    cell_unit = mc.obs_names.get_indexer(cells["metacell"].fillna(""))
    member = sp.csr_matrix((np.ones((cell_unit >= 0).sum()), (cell_unit[cell_unit >= 0], np.where(cell_unit >= 0)[0])), shape=(mc.n_obs, len(cells)))
    assert ((member @ cell_atac).astype(np.int32) != mc.X).nnz == 0, "member cells do not reproduce metacell counts"
    Y = fraction_open(mc).tocsr()
    split = mc.obs["split"].to_numpy()
    train = split == "train"

    result = {"fold": k, "heldout_lineage": lineage, "scope": "validation grid only (plan step 4.3)",
              "seeds": {"assignment": list(M.ASSIGNMENT_SEEDS), "half_split": list(M.HALF_SPLIT_SEEDS)}, "grid": {}}
    for name, (unit_split, region_split) in GRID.items():
        u = np.where(split == unit_split)[0]
        cols = (regions["split"] == region_split).to_numpy()
        units = mc.obs.iloc[u]
        obs = Y[u][:, cols].toarray()
        obs_train = Y[train][:, cols].toarray()
        variable = M.variable_regions(obs_train, mc.obs[train])
        local = np.full(mc.n_obs, -1)
        local[u] = np.arange(len(u))
        cu = np.where(cell_unit >= 0, local[cell_unit], -1)
        in_units = cu >= 0
        ceiling = M.ceilings(obs, units, cell_atac[in_units][:, cols], cu[in_units], variable)
        role = "oracle" if unit_split == "train" else "competitor"
        preds = {"region_mean": B.region_mean(obs_train, len(u)), "type_mean": B.type_mean(obs_train, mc.obs["cell_type"][train], units["cell_type"])}
        models = {m: {"role": role, "metrics": M.evaluate(p, obs, units, variable)} for m, p in preds.items()}
        if unit_split != "train" and region_split == "train":
            order = B.knn_order(mc.obsm["X_pca"][train], mc.obsm["X_pca"][u])
            curve = {kk: M.score(B.rna_knn(obs_train, order, kk), obs)["pearson_mean"] for kk in B.KNN_GRID if kk <= train.sum()}
            best = max(curve, key=curve.get)
            models["rna_knn"] = {"role": "competitor", "k": best, "k_curve": {str(kk): v for kk, v in curve.items()},
                                 "metrics": M.evaluate(B.rna_knn(obs_train, order, best), obs, units, variable)}
        result["grid"][name] = {"units": len(u), "regions": int(cols.sum()), "variable_regions": int(variable.sum()), "ceiling": ceiling, "models": models}
        csv += rows(k, name, "noise_ceiling", "ceiling", ceiling)
        for m, d in models.items():
            csv += rows(k, name, m, d["role"], d["metrics"])
        print(k, name, {m: round(d["metrics"]["all"]["pearson_mean"], 4) for m, d in models.items()},
              "ceiling", round(ceiling["all"]["pearson_ceiling_median"], 4), flush=True)
    (OUT / f"baselines_fold{k}.json").write_text(json.dumps(clean(result), indent=1) + "\n")

pd.DataFrame(csv).to_csv(OUT / "baselines_supplementary.csv", index=False)
