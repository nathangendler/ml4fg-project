"""Steps 2.2 and 2.3 on the validation grid of every PBMC fold. Step 4.3: no test-grid number is computed
before the primary endpoint is recorded, so test cells and test chromosomes are never scored here."""
import json
import math
import subprocess

import anndata as ad
import pandas as pd

from ml4fg import grid as G
from ml4fg import metrics as M
from ml4fg.baselines import score_baselines
from ml4fg.folds import FOLDS, load_fold
from ml4fg.paths import PROCESSED, ROOT

OUT = ROOT / "results" / "phase2"


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


def rows(fold, cell, model, role, metrics):
    return [{"fold": fold, "grid_cell": cell, "model": model, "role": role, "region_set": s, "metric": m, "value": v}
            for s, d in metrics.items() for m, v in d.items()]


commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
atac = ad.read_h5ad(PROCESSED / "atac.h5ad")
OUT.mkdir(parents=True, exist_ok=True)
csv = []
for k, lineage in FOLDS.items():
    fold = load_fold(k, sequences=False)
    cells_atac = G.cell_atac(fold, atac)
    result = {"fold": k, "heldout_lineage": lineage, "commit": commit, "scope": "validation grid only (plan step 4.3)",
              "seeds": {"assignment": list(M.ASSIGNMENT_SEEDS), "half_split": list(M.HALF_SPLIT_SEEDS)}, "grid": {}}
    for name in G.GRID:
        cell = G.grid_cell(fold, name, cells_atac)
        models = score_baselines(fold, cell)
        result["grid"][name] = {"units": len(cell.units), "regions": int(cell.regions.sum()), "variable_regions": int(cell.variable.sum()),
                                "ceiling": cell.ceiling, "models": models}
        csv += rows(k, name, "noise_ceiling", "ceiling", cell.ceiling)
        for m, d in models.items():
            csv += rows(k, name, m, d["role"], d["metrics"])
        print(k, name, {m: round(d["metrics"]["all"]["pearson_mean"], 4) for m, d in models.items()},
              "ceiling", round(cell.ceiling["all"]["pearson_ceiling_median"], 4), flush=True)
    (OUT / f"baselines_fold{k}.json").write_text(json.dumps(clean(result), indent=1) + "\n")

pd.DataFrame(csv).to_csv(OUT / "baselines_supplementary.csv", index=False)
