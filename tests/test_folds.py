import anndata as ad
import numpy as np
import pandas as pd
import pytest

from ml4fg import folds as F
from ml4fg.paths import PROCESSED

needs_folds = pytest.mark.skipif(not (F.fold_dir(3) / "fold.json").exists(), reason="run scripts/pbmc_folds.py")


def test_region_split_by_chromosome():
    assert F.region_split(["chr1", "chr8", "chr9", "chr16", "chr22"]).tolist() == ["train", "test", "test", "val", "train"]


def test_split_cells_holds_out_lineage_and_stratifies():
    types = np.array(["B"] * 20 + ["T"] * 100 + ["M"] * 50)
    heldout = types == "B"
    split = F.split_cells(types, heldout, seed=0)
    assert (split[heldout] == "test").all()
    for t, n in [("T", 100), ("M", 50)]:
        s = pd.Series(split[types == t]).value_counts()
        assert (s["train"], s["val"], s["test"]) == (n - 2 * round(n / 10), round(n / 10), round(n / 10))


def test_n_metacells():
    assert [F.n_metacells(n) for n in (15, 29, 30, 44, 45, 60, 300)] == [1, 1, 1, 1, 2, 2, 10]


def test_assign_metacells_one_per_15_and_drops_under_15():
    rng = np.random.default_rng(0)
    groups = pd.DataFrame({"split": ["train"] * 15 + ["train"] * 14 + ["val"] * 60, "cell_type": ["A"] * 15 + ["B"] * 14 + ["A"] * 60})
    labels, obs = F.assign_metacells(rng.normal(size=(89, 5)), groups)
    assert set(labels[:15]) == {0}
    assert (labels[15:29] == -1).all()
    assert len(set(labels[29:])) == 2 and (labels[29:] >= 1).all()
    assert obs.to_dict("records") == [{"split": "train", "cell_type": "A"}, {"split": "val", "cell_type": "A"}, {"split": "val", "cell_type": "A"}]


@pytest.fixture(scope="module", params=sorted(F.FOLDS))
def fold(request):
    return F.load_fold(request.param)


@needs_folds
def test_regions_in_one_split(fold):
    r = fold["regions"]
    assert r["peak"].is_unique
    assert set(r.loc[r.split == "test", "chrom"]) == {"chr8", "chr9"}
    assert set(r.loc[r.split == "val", "chrom"]) == {"chr16"}
    assert not set(r.loc[r.split == "train", "chrom"]) & {"chr8", "chr9", "chr16", "chrX", "chrY", "chrM"}
    assert (fold["metacells"].var_names == r["peak"].values).all()


@needs_folds
def test_no_cell_in_two_splits_and_lineage_fully_test(fold):
    cells, lineage = fold["cells"], fold["info"]["heldout_lineage"]
    assert cells.index.is_unique
    assert set(cells["split"]) == {"train", "val", "test"}
    assert (cells.loc[cells.coarse_type == lineage, "split"] == "test").all()
    assert not set(cells.loc[cells.split != "test", "cell_type"]) & set(fold["info"]["heldout_fine_types"])


@needs_folds
def test_metacell_members_share_split_and_type(fold):
    cells, mc = fold["cells"], fold["metacells"]
    members = cells[cells["metacell"].notna()]
    per = members.groupby("metacell").agg(split=("split", "unique"), cell_type=("cell_type", "unique"), n=("split", "size"))
    assert (per["split"].map(len) == 1).all() and (per["cell_type"].map(len) == 1).all()
    per = per.loc[mc.obs_names]
    assert (per["split"].str[0] == mc.obs["split"]).all()
    assert (per["cell_type"].str[0] == mc.obs["cell_type"]).all()
    assert (per["n"] == mc.obs["n_cells"]).all()


@needs_folds
def test_metacell_sums_member_cells(fold):
    cells, mc, regions = fold["cells"], fold["metacells"], fold["regions"]
    rna = ad.read_h5ad(PROCESSED / "rna.h5ad", backed="r")
    atac = ad.read_h5ad(PROCESSED / "atac.h5ad", backed="r")
    name = mc.obs_names[len(mc.obs_names) // 2]
    idx = np.where(cells["metacell"].values == name)[0]
    open_counts = np.asarray(atac.X[idx][:, regions["atac_index"].values].sum(0)).ravel()
    assert (mc[name].X.toarray().ravel() == open_counts).all()
    tf = "SPI1"
    j = list(mc.uns["tfs"]).index(tf)
    assert mc[name].obsm["tf_counts"][0, j] == rna.X[idx][:, rna.var_names.get_loc(tf)].sum()
    assert F.fraction_open(mc).max() <= 1.0


@needs_folds
def test_b_fold_lists_pax5_and_ebf1_untrained():
    info = F.load_fold(1)["info"]
    assert {"PAX5", "EBF1"} <= set(info["untrained_tfs"])
