"""Final PBMC grids and descriptive scores; no fitting on test observations.

Prediction rows are test-split metacells in source order. Columns are regions
whose split is train or test, also in source order. ``cells_atac``, when supplied,
is the aligned binary matrix returned by :func:`ml4fg.grid.cell_atac`.
"""
import warnings

import numpy as np

from ml4fg import baselines as B
from ml4fg import metrics as M
from ml4fg.folds import fraction_open
from ml4fg.grid import GridCell, cell_units


FINAL_GRIDS = {
    "test_metacells_x_train_chroms": "train",
    "test_metacells_x_chr8_chr9": "test",
}


def json_compatible(value):
    """Convert undefined scientific values to JSON null, retaining finite numbers."""
    if isinstance(value, dict):
        return {str(k): json_compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_compatible(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _unavailable(reason, **counts):
    return {"status": "unavailable", "reason": reason, **counts}


def _make_cell(fold, name, unit_split, region_split):
    mc, regions = fold["metacells"], fold["regions"]
    units = np.flatnonzero(mc.obs["split"].to_numpy() == unit_split)
    train = np.flatnonzero(mc.obs["split"].to_numpy() == "train")
    cols = (regions["split"] == region_split).to_numpy()
    Y = fraction_open(mc).tocsr()
    obs, obs_train = Y[units][:, cols].toarray(), Y[train][:, cols].toarray()
    unit_table, train_table = mc.obs.iloc[units], mc.obs.iloc[train]
    variable = M.variable_regions(obs_train, train_table) if len(train) and cols.any() else np.zeros(cols.sum(), bool)
    return GridCell(name, unit_split, region_split, units, train, cols, obs, obs_train,
                    unit_table, train_table, variable, None)


def _ceilings(fold, cell, rows, cells_atac):
    if cells_atac is None:
        return _unavailable("member-cell ATAC was not supplied")
    obs, units = cell.obs[rows], cell.unit_table.iloc[np.flatnonzero(rows)]
    if not len(units) or not obs.shape[1]:
        return _unavailable("no units or regions", n_units=len(units), n_regions=obs.shape[1])
    eligible = units["n_cells"].to_numpy() >= 2
    if not eligible.any():
        return _unavailable("no metacell has two member cells", n_skipped_units=len(units))
    halves = M.assign_halves(units["cell_type"])
    pairs = M.crossfit_pairs(obs, units, halves)
    if any(pair is not None and not eligible[pair[1]].any() for pair in pairs):
        return _unavailable("a cross-fit scoring half has no metacell with two member cells",
                            n_skipped_units=int((~eligible).sum()))
    cu = cell_units(fold, cell.units[rows])
    if cells_atac.shape != (len(fold["cells"]), len(fold["regions"])):
        raise ValueError("cells_atac must have aligned fold-cell rows and region columns")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # Undefined ceilings are serialized as null.
        result = M.ceilings(obs, units, cells_atac[cu >= 0][:, cell.regions], cu[cu >= 0],
                            cell.variable if cell.variable.any() else None, halves)
    if not cell.variable.any():
        result["variable"] = _unavailable("the training-defined variable set is empty", n_regions=0)
    return json_compatible(result)


def final_cells(fold, cells_atac=None) -> dict:
    """Combined seen/held-out test pools; leave the historical grid.GRID unchanged."""
    mc, regions = fold["metacells"], fold["regions"]
    if not mc.obs_names.is_unique or not regions["peak"].is_unique:
        raise ValueError("metacell and region IDs must be unique")
    if mc.n_vars != len(regions):
        raise ValueError("metacell columns must align with the fold regions")
    if not np.array_equal(regions["split"].eq("test"), regions["chrom"].isin(["chr8", "chr9"])):
        raise ValueError("test regions must be exactly chr8 and chr9")
    result = {}
    for name, region_split in FINAL_GRIDS.items():
        cell = _make_cell(fold, name, "test", region_split)
        if cells_atac is not None:
            from dataclasses import replace
            cell = replace(cell, ceiling=_ceilings(fold, cell, np.ones(len(cell.units), bool), cells_atac))
        result[name] = cell
    return result


def fit_baselines(fold) -> dict:
    """Select RNA-neighbour k using validation units and train chromosomes only.

    Mean baselines have no tuned parameters; their targets are always the frozen
    training metacells. The returned JSON-compatible record freezes k and its
    selection source, and can be persisted before any test scoring.
    """
    cell = _make_cell(fold, "val_metacells_x_train_chroms", "val", "train")
    record = {"validation_grid": cell.name, "train_unit_ids": cell.train_table.index.tolist(),
              "validation_unit_ids": cell.unit_table.index.tolist(),
              "region_ids": fold["regions"].loc[cell.regions, "peak"].tolist()}
    if not len(cell.units) or not len(cell.train_units) or not cell.regions.any():
        return {"rna_knn": record | _unavailable("RNA k selection needs training and validation units and regions")}
    pcs = fold["metacells"].obsm["X_pca"]
    order = B.knn_order(pcs[cell.train_units], pcs[cell.units])
    curve = {k: M.score(B.rna_knn(cell.obs_train, order, k), cell.obs)["pearson_mean"]
             for k in B.KNN_GRID if k <= len(cell.train_units)}
    finite = {k: value for k, value in curve.items() if np.isfinite(value)}
    if not finite:
        return {"rna_knn": record | _unavailable("validation per-region Pearson is undefined") | {"k_curve": json_compatible(curve)}}
    return {"rna_knn": record | {"status": "available", "k": max(finite, key=finite.get),
                                  "selection_metric": "pearson_mean", "k_curve": json_compatible(curve)}}


def _metric_summary(pred, obs, units, variable):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # Constant-region summaries can be undefined.
        result = M.evaluate(pred, obs, units, variable if variable.any() else None)
    if not variable.any():
        result["variable"] = _unavailable("the training-defined variable set is empty", n_regions=0)
    heldout = units["heldout"].to_numpy(bool)
    if not (heldout.any() and (~heldout).any()):
        result["differential"] = _unavailable("requires both held-out and seen-type units")
    elif result["differential"].get("n_pairs") == 0:
        result["differential"] |= _unavailable("no cross-fit assignment contains both strata in both halves")
    return json_compatible(result)


def _score_cell(fold, cell, pred, cells_atac, supported=None, reason=None, ceiling_cache=None):
    heldout = cell.unit_table["heldout"].to_numpy(bool)
    supported = np.ones(len(cell.units), bool) if supported is None else np.asarray(supported, bool)
    out = {"region_split": cell.region_split,
           "variable_role": "descriptive_target_informed" if cell.region_split == "test" else "training_defined",
           "strata": {}}
    for label, mask in {"combined": np.ones(len(heldout), bool), "seen": ~heldout, "heldout": heldout}.items():
        rows = mask & supported
        counts = {"n_units": int(rows.sum()), "n_regions": int(cell.regions.sum()),
                  "n_requested_units": int(mask.sum()), "n_excluded_units": int((mask & ~supported).sum())}
        if pred is None or not rows.any() or not cell.regions.any():
            out["strata"][label] = _unavailable(reason or "no units or regions", **counts)
            continue
        units, obs = cell.unit_table.iloc[np.flatnonzero(rows)], cell.obs[rows]
        # Share only identical ordered unit pools on the same immutable fold/ATAC
        # objects. In particular, a type-mean's supported subset is not the full
        # combined or seen stratum when some fine types are absent from training.
        cache_key = (id(fold), id(cells_atac), cell.name, tuple(units.index))
        if ceiling_cache is None:
            ceilings = _ceilings(fold, cell, rows, cells_atac)
        else:
            if cache_key not in ceiling_cache:
                ceiling_cache[cache_key] = _ceilings(fold, cell, rows, cells_atac)
            ceilings = ceiling_cache[cache_key]
        summary = {"status": "partial" if counts["n_excluded_units"] else "available", **counts,
                   "metrics": _metric_summary(pred[rows], obs, units, cell.variable),
                   "ceilings": ceilings}
        if counts["n_excluded_units"]:
            summary["reason"] = reason or "unsupported units excluded"
        out["strata"][label] = summary
    return out


def score_predictions(fold, probabilities, *, cells_atac=None, ceiling_cache=None) -> dict:
    """Score probabilities in the ordered combined final-prediction layout.

    ``ceiling_cache`` may be a shared fresh dict for one evaluation invocation;
    do not mutate the fold/ATAC objects while that invocation uses the cache.
    """
    cells = final_cells(fold)
    included = fold["regions"]["split"].isin(["train", "test"]).to_numpy()
    pred = np.asarray(probabilities)
    n_test = int((fold["metacells"].obs["split"] == "test").sum())
    if pred.shape != (n_test, int(included.sum())):
        raise ValueError("probabilities must align with test units and train/test regions in source order")
    if not np.isfinite(pred).all() or ((pred < 0) | (pred > 1)).any():
        raise ValueError("probabilities must be finite and within [0, 1]")
    return {"grids": {name: _score_cell(fold, cell, pred[:, cell.regions[included]], cells_atac,
                                       ceiling_cache=ceiling_cache)
                       for name, cell in cells.items()}}


def score_final_baselines(fold, fitted, *, cells_atac=None, ceiling_cache=None) -> dict:
    """Apply frozen validation choices, optionally sharing score_predictions' ceiling cache."""
    cells = final_cells(fold)
    selected = fitted["rna_knn"]
    train_ids = next(iter(cells.values())).train_table.index.tolist()
    if selected["train_unit_ids"] != train_ids:
        raise ValueError("fitted baseline training unit IDs do not match this fold")
    region_ids = fold["regions"].loc[fold["regions"]["split"].eq("train"), "peak"].tolist()
    val_ids = fold["metacells"].obs_names[fold["metacells"].obs["split"].eq("val")].tolist()
    if selected["region_ids"] != region_ids or selected["validation_unit_ids"] != val_ids:
        raise ValueError("fitted baseline validation/region IDs do not match this fold")
    output = {name: {"grids": {}} for name in ("region_mean", "type_mean", "rna_knn")}
    for name, cell in cells.items():
        role = "competitor" if cell.region_split == "train" else "oracle"
        supported = (~cell.unit_table["heldout"].to_numpy(bool)
                     & cell.unit_table["cell_type"].isin(cell.train_table["cell_type"]).to_numpy())
        mean = B.region_mean(cell.obs_train, len(cell.units)) if len(cell.train_units) else None
        by_type = np.zeros(cell.obs.shape)
        if supported.any():
            by_type[supported] = B.type_mean(cell.obs_train, cell.train_table["cell_type"].to_numpy(),
                                            cell.unit_table["cell_type"].to_numpy()[supported])
        output["region_mean"]["grids"][name] = {"role": role, **_score_cell(
            fold, cell, mean, cells_atac, reason="no training metacells" if mean is None else None,
            ceiling_cache=ceiling_cache)}
        output["type_mean"]["grids"][name] = {"role": role, **_score_cell(
            fold, cell, by_type, cells_atac, supported, "within-type means require a supported seen type",
            ceiling_cache=ceiling_cache)}
        knn, why = None, "RNA neighbours are unavailable on unseen chromosomes"
        if cell.region_split == "train" and selected["status"] == "available":
            k = selected["k"]
            if not isinstance(k, int) or not 1 <= k <= len(cell.train_units):
                raise ValueError("fitted RNA k is invalid for this training fold")
            pcs = fold["metacells"].obsm["X_pca"]
            knn = B.rna_knn(cell.obs_train, B.knn_order(pcs[cell.train_units], pcs[cell.units]), k)
            why = None
        elif cell.region_split == "train":
            why = selected["reason"]
        output["rna_knn"]["grids"][name] = {"role": "competitor" if knn is not None else "unavailable",
                                                **_score_cell(fold, cell, knn, cells_atac, reason=why,
                                                              ceiling_cache=ceiling_cache)}
    return {"baselines": output}
