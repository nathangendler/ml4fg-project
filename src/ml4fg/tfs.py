import json
from pathlib import Path

import numpy as np
import pandas as pd


def lambert_tfs(path: Path) -> set[str]:
    lam = pd.read_csv(path)
    return set(lam.loc[lam["Is TF?"] == "Yes", "HGNC symbol"].astype(str))


def jaspar_motifs(path: Path) -> pd.DataFrame:
    """One row per (TF name, matrix); `dimer` marks matrices named A::B."""
    jas = json.loads(Path(path).read_text())
    assert jas["next"] is None
    rows = []
    for r in jas["results"]:
        parts = r["name"].upper().split("::")
        rows += [{"tf": p, "matrix_id": r["matrix_id"], "dimer": len(parts) > 1} for p in parts]
    return pd.DataFrame(rows)


def tf_table(rna, lambert: set[str], motifs: pd.DataFrame, min_detection: float = 0.01) -> pd.DataFrame:
    """Lambert TFs with a JASPAR motif and detected in at least `min_detection` of the cells of `rna` (raw counts)."""
    by_tf = motifs.groupby("tf").agg(matrices=("matrix_id", lambda m: ",".join(sorted(m))), dimer_only=("dimer", "all"))
    genes = sorted(lambert & set(by_tf.index) & set(rna.var_names))
    X = rna[:, genes].X
    detection = np.asarray((X > 0).mean(0)).ravel()
    table = by_tf.loc[genes].assign(detection=detection)
    table = table[table.detection >= min_detection]
    return table.rename_axis("gene").reset_index()[["gene", "detection", "dimer_only", "matrices"]]


def load_tf_list(path: Path) -> list[str]:
    return pd.read_csv(path, sep="\t")["gene"].tolist()
