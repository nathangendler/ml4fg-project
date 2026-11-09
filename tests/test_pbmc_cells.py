import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from ml4fg.paths import PROCESSED, RESULTS
from ml4fg.pbmc import AUTOSOMES, HELDOUT_LINEAGES, MIN_LABEL_CELLS, mixed_clusters

BARCODES = Path(__file__).parent / "data" / "pbmc_barcodes"
needs_qc = pytest.mark.skipif(not (PROCESSED / "qc_cells.tsv.gz").exists(), reason="run scripts/pbmc_qc.py")
needs_labels = pytest.mark.skipif(not (PROCESSED / "rna.h5ad").exists(), reason="run scripts/pbmc_labels.py")


def barcodes(name):
    return (BARCODES / f"{name}.txt").read_text().split()


def test_mixed_rule_on_hand_built_clusters():
    det = pd.DataFrame(
        {
            "MS4A1": [0.9, 0.9, 0.0, 0.0, 0.0, 0.0],
            "CD79A": [0.9, 0.9, 0.0, 0.0, 0.0, 0.0],
            "CD14": [0.6, 0.0, 0.6, 0.0, 0.0, 0.0],
            "FCGR3A": [0.0, 0.0, 0.0, 0.0, 0.7, 0.0],
            "CD3E": [0.0, 0.6, 0.6, 0.7, 0.0, 0.0],
            "CD3D": [0.0, 0.0, 0.0, 0.7, 0.0, 0.51],
        },
        index=["b_mono", "b_t", "mono_t", "t", "nk_cd16", "t_cd3d_only"],
    )
    assert mixed_clusters(det) == ["b_mono", "b_t", "mono_t"]


@pytest.fixture(scope="module")
def qc():
    return pd.read_csv(PROCESSED / "qc_cells.tsv.gz", sep="\t", index_col="barcode")


@needs_qc
@pytest.mark.parametrize("name", ["mixed_b_mono", "mixed_b_t", "mixed_mono_t"])
def test_probe_mixed_clusters_removed(qc, name):
    cells = qc.loc[barcodes(name)]
    assert cells["mixed_cluster"].all()
    assert not cells["retained"].any()


@needs_qc
def test_cytotoxic_t_kept_by_cluster_rule(qc):
    cells = qc.loc[barcodes("cytotoxic_t")]
    assert len(cells) == 1048
    assert not cells["mixed_cluster"].any()
    assert (cells["retained"] == ~cells["scrublet_doublet"]).all()
    assert cells["retained"].sum() == 934


@needs_qc
def test_pinned_scrublet_settings_and_counts():
    facts = json.loads((RESULTS / "qc.json").read_text())
    s = facts["scrublet"]
    assert (s["expected_doublet_rate"], s["threshold"], s["random_state"]) == (0.08, 0.25, 0)
    assert (s["removed"], facts["cluster_rule"]["removed"], facts["cells_retained"], facts["peaks_kept"]) == (863, 636, 10497, 95896)


@needs_qc
def test_qc_counts_recorded(qc):
    facts = json.loads((RESULTS / "qc.json").read_text())
    assert facts["cells_qc"] == 11395 == len(qc)
    assert facts["scrublet"]["removed"] == int(qc["scrublet_doublet"].sum())
    assert facts["cluster_rule"]["removed"] == int(qc["mixed_cluster"].sum())
    assert facts["cells_retained"] == int(qc["retained"].sum()) == 11395 - int((qc["scrublet_doublet"] | qc["mixed_cluster"]).sum())


@needs_qc
def test_atac_binary_autosomal_and_1pct():
    atac = ad.read_h5ad(PROCESSED / "atac.h5ad")
    facts = json.loads((RESULTS / "qc.json").read_text())
    assert atac.shape == (facts["cells_retained"], facts["peaks_kept"])
    assert set(np.unique(atac.X.data)) == {1}
    assert set(atac.var["chrom"]) <= set(AUTOSOMES)
    assert (np.asarray(atac.X.mean(0)).ravel() >= 0.01).all()


EXPECTED_PEAK = {
    "MS4A1": lambda fine, coarse: coarse == "B cells",
    "CD3E": lambda fine, coarse: coarse == "T cells",
    "CD8A": lambda fine, coarse: coarse == "T cells" and any(k in fine for k in ("cytotoxic", "CD8", "MAIT")),
    "NKG7": lambda fine, coarse: coarse == "ILC",
    "CD14": lambda fine, coarse: fine == "Classical monocytes",
    "FCGR3A": lambda fine, coarse: fine == "Non-classical monocytes",
    "LILRA4": lambda fine, coarse: fine == "pDC",
}


@pytest.fixture(scope="module")
def marker_means():
    rna = ad.read_h5ad(PROCESSED / "rna.h5ad")
    total = np.asarray(rna.X.sum(1)).ravel()
    lg = np.log1p(rna[:, list(EXPECTED_PEAK)].X.toarray() / total[:, None] * 1e4)
    fine = rna.obs["cell_type"].astype(str).values
    sizes = pd.Series(fine).value_counts()
    big = sizes.index[sizes >= MIN_LABEL_CELLS]
    means = pd.DataFrame(lg, columns=list(EXPECTED_PEAK)).groupby(fine).mean().loc[big]
    coarse_of = rna.obs.groupby("cell_type", observed=True)["coarse_type"].first().astype(str)
    return means, coarse_of


@needs_labels
@pytest.mark.parametrize("marker", list(EXPECTED_PEAK))
def test_marker_peaks_in_expected_label(marker_means, marker):
    means, coarse_of = marker_means
    fine = means[marker].idxmax()
    assert EXPECTED_PEAK[marker](fine, coarse_of[fine]), (marker, fine, coarse_of[fine])


@needs_labels
def test_label_table_and_heldout_sizes():
    rna = ad.read_h5ad(PROCESSED / "rna.h5ad")
    table = pd.read_csv(RESULTS / "cell_labels.tsv", sep="\t")
    assert table["n_cells"].sum() == rna.n_obs
    assert "Plasma cells" in set(table["cell_type"])
    assert table.groupby("cell_type")["coarse_type"].nunique().max() == 1
    for lineage in HELDOUT_LINEAGES:
        assert (rna.obs["coarse_type"] == lineage).sum() >= 300, lineage
