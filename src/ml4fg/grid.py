"""Evaluation grid cells for one fold. Only validation cells are defined: step 4.3 forbids any test-grid
number before the primary endpoint is recorded."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ml4fg import metrics as M
from ml4fg.folds import fraction_open

GRID = {
    "val_metacells_x_train_chroms": ("val", "train"),
    "val_metacells_x_chr16": ("val", "val"),
    "train_metacells_x_chr16": ("train", "val"),
}


def cell_atac(fold, atac) -> sp.csr_matrix:
    """Per-cell 0/1 ATAC, rows in fold["cells"] order and columns in region order, checked to reproduce the
    metacell counts."""
    cells, regions = fold["cells"], fold["regions"]
    X = sp.csr_matrix(atac[cells.index].X).tocsc()[:, regions["atac_index"].to_numpy()].tocsr()
    return checked_cell_atac(fold, X)


def checked_cell_atac(fold, X) -> sp.csr_matrix:
    """`X` (fold cells, regions), after checking that each metacell's member cells sum to its counts."""
    mc = fold["metacells"]
    unit = cell_units(fold, np.arange(mc.n_obs))
    member = sp.csr_matrix((np.ones((unit >= 0).sum()), (unit[unit >= 0], np.where(unit >= 0)[0])), shape=(mc.n_obs, len(fold["cells"])))
    assert ((member @ X).astype(np.int64) != sp.csr_matrix(mc.X).astype(np.int64)).nnz == 0, "member cells do not reproduce metacell counts"
    return X


def cell_units(fold, units) -> np.ndarray:
    """Per cell, its metacell's position in `units` (metacell row indices), or -1."""
    local = np.full(fold["metacells"].n_obs + 1, -1)
    local[np.asarray(units)] = np.arange(len(units))
    row = fold["metacells"].obs_names.get_indexer(fold["cells"]["metacell"].fillna("").astype(str))
    return local[row]


@dataclass(frozen=True)
class GridCell:
    name: str
    unit_split: str
    region_split: str
    units: np.ndarray
    train_units: np.ndarray
    regions: np.ndarray
    obs: np.ndarray
    obs_train: np.ndarray
    unit_table: pd.DataFrame
    train_table: pd.DataFrame
    variable: np.ndarray
    ceiling: dict | None


def grid_cell(fold, name, cells_atac=None) -> GridCell:
    """Units (metacell rows), region mask, observed fractions for the units and for the training metacells,
    unit tables, the variable set (from training metacells only) and, given `cell_atac(fold, atac)`, the
    noise ceilings."""
    unit_split, region_split = GRID[name]
    mc, regions = fold["metacells"], fold["regions"]
    split = mc.obs["split"].to_numpy()
    units = np.where(split == unit_split)[0]
    train = np.where(split == "train")[0]
    cols = (regions["split"] == region_split).to_numpy()
    Y = fraction_open(mc).tocsr()
    obs = Y[units][:, cols].toarray()
    obs_train = Y[train][:, cols].toarray()
    unit_table, train_table = mc.obs.iloc[units], mc.obs.iloc[train]
    variable = M.variable_regions(obs_train, train_table)
    ceiling = None
    if cells_atac is not None:
        cu = cell_units(fold, units)
        ceiling = M.ceilings(obs, unit_table, cells_atac[cu >= 0][:, cols], cu[cu >= 0], variable)
    return GridCell(name, unit_split, region_split, units, train, cols, obs, obs_train, unit_table, train_table, variable, ceiling)
