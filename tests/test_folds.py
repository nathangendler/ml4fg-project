import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc

from ml4fg import folds as F
from ml4fg.paths import PROCESSED
from ml4fg.pbmc import lognorm

needs_folds = pytest.mark.skipif(not (F.fold_dir(3) / "fold.json").exists(), reason="run scripts/pbmc_folds.py")


def test_region_split_by_chromosome():
    assert F.region_split(["chr1", "chr8", "chr9", "chr16", "chr22"]).tolist() == ["train", "test", "test", "val", "train"]


def test_split_cells_holds_out_lineage_and_stratifies():
    types = np.array(["B"] * 20 + ["T"] * 100 + ["M"] * 52)
    heldout = types == "B"
    excluded = np.zeros(len(types), bool)
    excluded[-2:] = True
    split = F.split_cells(types, heldout, excluded, seed=0)
    assert (split[heldout] == "test").all()
    assert (split[excluded] == "excluded").all()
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
    return F.load_fold(request.param, sequences=False)


@pytest.fixture(scope="module")
def cell_data():
    rna = ad.read_h5ad(PROCESSED / "rna.h5ad")
    atac = ad.read_h5ad(PROCESSED / "atac.h5ad")
    return rna, atac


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
    assert set(cells["split"]) == {"train", "val", "test", "excluded"}
    assert (cells.loc[cells.split == "excluded", "metacell"].isna()).all()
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
def test_cells_match_atac_barcodes(fold, cell_data):
    rna, atac = cell_data
    assert (fold["cells"].index == atac.obs_names).all()
    assert (rna.obs_names == atac.obs_names).all()


@needs_folds
def test_no_cell_predicted_as_heldout_class_in_any_split(fold, cell_data):
    rna, _ = cell_data
    cells, lineage = fold["cells"], fold["info"]["heldout_lineage"]
    predicted = rna.obs["low_predicted_coarse"].astype(str).values == lineage
    in_split = cells["split"].isin(F.SPLITS).values
    assert not (predicted & in_split & ~cells["heldout"].values).any()
    assert (predicted & ~cells["heldout"].values).sum() == fold["info"]["excluded_predicted_heldout_class"]


@needs_folds
def test_every_metacell_sums_its_member_cells(fold, cell_data):
    rna, atac = cell_data
    cells, mc, regions = fold["cells"], fold["metacells"], fold["regions"]
    member = cells["metacell"].map({m: i for i, m in enumerate(mc.obs_names)}).fillna(-1).astype(int).values
    M = F.membership(member, mc.n_obs)
    open_counts = M @ atac.X[:, regions["atac_index"].values].astype(np.float32)
    assert (open_counts != mc.X).nnz == 0
    tf_counts = (M @ rna[:, list(mc.uns["tfs"])].X).toarray()
    assert np.array_equal(tf_counts, mc.obsm["tf_counts"])
    assert (F.fraction_open(mc).max() <= 1.0)


@needs_folds
def test_pca_fit_on_training_cells_only(fold, cell_data):
    rna, _ = cell_data
    pca = fold["metacells"].uns["pca"]
    train = fold["cells"]["split"].values == "train"
    sub = rna[train, list(pca["hvg"])]
    total = np.asarray(rna[train].X.sum(1)).ravel()
    lg = np.log1p(sub.X.toarray() / total[:, None] * 1e4)
    assert np.allclose(lg.mean(0), pca["mean"], atol=1e-5)


@needs_folds
def test_hvgs_chosen_on_training_cells(fold, cell_data):
    rna, _ = cell_data
    train = fold["cells"]["split"].values == "train"
    lg = lognorm(rna)[train].copy()
    hvg = sc.pp.highly_variable_genes(lg, n_top_genes=2000, inplace=False)["highly_variable"].values
    assert lg.var_names[hvg].tolist() == list(fold["metacells"].uns["pca"]["hvg"])


@needs_folds
def test_pinned_fold_counts():
    expected = {
        1: ({"train": 7774, "val": 972, "test": 1727}, 24, {"train": 260, "val": 31, "test": 56}),
        2: ({"train": 5754, "val": 722, "test": 3979}, 42, {"train": 191, "val": 23, "test": 131}),
        3: ({"train": 8014, "val": 1003, "test": 1395}, 85, {"train": 265, "val": 32, "test": 46}),
    }
    for k, (cells, excluded, metacells) in expected.items():
        info = F.load_fold(k, sequences=False)["info"]
        assert (info["cells"], info["excluded_predicted_heldout_class"], info["metacells"]) == (cells, excluded, metacells)


@needs_folds
def test_load_fold_exposes_sequences():
    fold = F.load_fold(1)
    assert fold["sequences"].shape == (len(fold["regions"]), 1344, 4)
    assert fold["sequences"].dtype == np.uint8


@needs_folds
def test_b_fold_lists_pax5_and_ebf1_untrained():
    info = F.load_fold(1, sequences=False)["info"]
    assert {"PAX5", "EBF1"} <= set(info["untrained_tfs"])
