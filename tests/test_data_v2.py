import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from ml4fg import folds as F
from ml4fg.paths import RAW, ROOT, fold_root

PEAKS = ["chr1:100-600", "chr2:100-600", "chr3:100-600", "chrX:100-600"]
TFS = ["SPI1", "PAX5", "JUN", "NOMOTIF"]


def cells():
    """200 cells: the first 50 train, the rest held out or in other splits."""
    train = np.zeros(200, bool)
    train[:50] = True
    return train


def test_peak_filter_uses_training_cells_only():
    train = cells()
    X = np.zeros((200, len(PEAKS)), np.uint8)
    X[100:120, 0] = 1  # held-out cells only: 10% of all cells, 0% of training cells
    X[:1, 1] = 1  # one training cell: 2% of training cells, 0.5% of all cells
    X[:, 2] = 1
    X[:, 3] = 1  # not autosomal
    chrom = [p.split(":")[0] for p in PEAKS]
    kept = F.training_peaks(sp.csr_matrix(X), chrom, train)
    assert [p for p, k in zip(PEAKS, kept) if k] == ["chr2:100-600", "chr3:100-600"]


def test_tf_filter_uses_training_cells_only():
    train = cells()
    X = np.zeros((200, len(TFS)), np.float32)
    X[100:120, 0] = 3  # held-out cells only
    X[:1, 1] = 1  # one training cell
    X[:, 2] = 2
    X[:, 3] = 2  # no JASPAR motif
    rna = ad.AnnData(X=sp.csr_matrix(X), var=pd.DataFrame(index=TFS))
    motifs = pd.DataFrame([{"tf": t, "matrix_id": f"MA000{i}.1", "dimer": False} for i, t in enumerate(TFS[:3])])
    table = F.training_tfs(rna, train, set(TFS), motifs)
    assert table["gene"].tolist() == ["JUN", "PAX5"]
    assert table["detection"].tolist() == pytest.approx([1.0, 0.02])


def test_metacell_count_follows_size():
    assert [F.n_metacells(n, 10) for n in (15, 24, 25, 300)] == [2, 2, 2, 30]
    rng = np.random.default_rng(0)
    groups = pd.DataFrame({"split": ["train"] * 40, "cell_type": ["A"] * 40})
    labels, obs = F.assign_metacells(rng.normal(size=(40, 5)), groups, size=10)
    assert sorted(set(labels)) == [0, 1, 2, 3] and len(obs) == 4


def test_fold_root_is_one_directory_per_size_and_fold():
    assert fold_root("v2", 10, 3) == ROOT / "data" / "processed" / "pbmc_v2" / "size10" / "fold3"


def test_project_matches_sklearn_transform_bit_for_bit():
    from sklearn.decomposition import PCA

    from ml4fg.pbmc import lognorm

    rng = np.random.default_rng(0)
    rna = ad.AnnData(X=sp.csr_matrix(rng.poisson(0.5, size=(80, 2100)).astype(np.float32)), var=pd.DataFrame(index=[f"g{i}" for i in range(2100)]))
    lg = lognorm(rna)
    train = np.arange(80) < 60
    fit = F.fit_pca(lg, train)
    hvg = lg.var_names.isin(fit["hvg"])
    X = lg.X[:, hvg].toarray()
    sk = PCA(n_components=30, svd_solver="arpack", random_state=F.PCA_SEED).fit(X[train])
    assert np.array_equal(sk.components_, fit["components"])
    assert np.array_equal(sk.transform(X).astype(np.float32), F.project(lg, fit))


needs_v2 = pytest.mark.skipif(not (fold_root("v2", 10, 3) / "fold.json").exists(), reason="run scripts/pbmc_data_v2.py")


@needs_v2
@pytest.mark.parametrize("size", [30, 10])
@pytest.mark.parametrize("k", sorted(F.FOLDS))
def test_v2_fold_is_self_contained_and_keeps_v1_cells(k, size):
    fold = F.load_fold(k, root=fold_root("v2", size, k))
    v1 = F.load_fold(k, sequences=False)
    regions, mc = fold["regions"], fold["metacells"]
    assert (mc.var_names == regions["peak"].values).all()
    assert fold["sequences"].shape == (len(regions), 1344, 4)
    assert set(regions.loc[regions.split == "test", "chrom"]) == {"chr8", "chr9"}
    assert set(regions.loc[regions.split == "val", "chrom"]) == {"chr16"}
    assert (fold["cells"]["split"] == v1["cells"]["split"]).all()
    if size == 30:
        assert fold["cells"]["metacell"].fillna("").equals(v1["cells"]["metacell"].fillna(""))
    tfs = pd.read_csv(ROOT / "results" / "phase1_v2" / f"tf_list_fold{k}.tsv", sep="\t")["gene"].tolist()
    assert list(mc.uns["tfs"]) == tfs and mc.obsm["tf_counts"].shape == (mc.n_obs, len(tfs))


@needs_v2
def test_v2_fold1_drops_b_cell_tfs_seen_only_in_held_out_cells():
    tfs = set(pd.read_csv(ROOT / "results" / "phase1_v2" / "tf_list_fold1.tsv", sep="\t")["gene"])
    assert not {"PAX5", "EBF1"} & tfs
    assert {"SPI1", "TBX21"} <= tfs


MONOCYTE_PEAK = "chr9:133855595-133856540"


@needs_v2
@pytest.mark.parametrize("size", [30, 10])
def test_v2_keeps_a_monocyte_only_peak_only_in_folds_that_train_on_monocytes(size):
    """In v1 atac.h5ad this peak is open in 17.9% of all cells, 56.0% of monocytes and 0.73% of other cells: the most
    widely open of the 24,568 peaks in v1 and fold-1 v2 regions but not in fold-2 v2 regions. Fold 2 holds out
    monocytes, so its training cells do not reach 1%."""
    assert MONOCYTE_PEAK in set(F.load_regions()["peak"])
    held = {k: MONOCYTE_PEAK in set(F.load_regions(fold_root("v2", size, k))["peak"]) for k in F.FOLDS}
    assert held == {1: True, 2: False, 3: True}


@needs_v2
@pytest.mark.skipif(not (RAW / "pbmc.h5").exists(), reason="no raw 10x matrix")
def test_v2_regions_are_open_in_one_percent_of_each_folds_training_cells():
    """Read from the raw 10x matrix: metacell sums miss training cells of dropped small types, and v1 atac.h5ad lacks
    the peaks v2 gained."""
    from ml4fg.pbmc import load_pbmc

    _, atac = load_pbmc(RAW / "pbmc.h5")
    for k in F.FOLDS:
        for size in (30, 10):
            root = fold_root("v2", size, k)
            cells = pd.read_csv(root / "cells.tsv.gz", sep="\t", index_col="barcode")
            regions = F.load_regions(root)
            X = atac[cells.index[cells["split"] == "train"], regions["atac_index"].values].X
            assert np.asarray((X > 0).mean(0)).min() >= F.PEAK_MIN_FRACTION, (k, size)
