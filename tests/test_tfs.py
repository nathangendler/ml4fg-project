import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from ml4fg.paths import RESULTS
from ml4fg.tfs import load_tf_list, tf_table

TF_LIST = RESULTS / "tf_list_pbmc.tsv"


def test_tf_rule_on_hand_built_data():
    X = np.zeros((100, 5))
    X[:5, 0] = 1
    X[:1, 1] = 3
    X[:50, 2] = 2
    X[:50, 3] = 1
    X[:10, 4] = 1
    rna = ad.AnnData(X=sp.csr_matrix(X), var=pd.DataFrame(index=["SPI1", "RARE", "NOMOTIF", "RXRA", "JUN"]))
    motifs = pd.DataFrame(
        [
            {"tf": "SPI1", "matrix_id": "MA0080.7", "dimer": False},
            {"tf": "RARE", "matrix_id": "MA9999.1", "dimer": False},
            {"tf": "RXRA", "matrix_id": "MA0159.2", "dimer": True},
            {"tf": "RARA", "matrix_id": "MA0159.2", "dimer": True},
            {"tf": "JUN", "matrix_id": "MA0488.2", "dimer": False},
            {"tf": "FOS", "matrix_id": "MA0099.4", "dimer": True},
            {"tf": "JUN", "matrix_id": "MA0099.4", "dimer": True},
        ]
    )
    table = tf_table(rna, {"SPI1", "RARE", "NOMOTIF", "RXRA", "RARA", "JUN", "FOS"}, motifs, min_detection=0.02)
    assert table["gene"].tolist() == ["JUN", "RXRA", "SPI1"]
    assert table["dimer_only"].tolist() == [False, True, False]
    assert table["matrices"].tolist() == ["MA0099.4,MA0488.2", "MA0159.2", "MA0080.7"]
    assert table["detection"].tolist() == pytest.approx([0.1, 0.5, 0.05])


@pytest.mark.skipif(not TF_LIST.exists(), reason="run scripts/pbmc_tfs.py")
def test_pbmc_tf_list():
    tfs = load_tf_list(TF_LIST)
    summary = json.loads((RESULTS / "tfs.json").read_text())
    assert {"SPI1", "CEBPA", "PAX5", "TBX21"} <= set(tfs)
    assert len(tfs) == len(set(tfs)) == summary["tfs_final"]
    table = pd.read_csv(TF_LIST, sep="\t")
    assert (table["detection"] >= 0.01).all()
    assert sorted(table.loc[table.dimer_only, "gene"]) == summary["dimer_only"]
