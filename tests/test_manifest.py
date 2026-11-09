import pytest

from ml4fg.manifest import read_manifest, sha256
from ml4fg.paths import MANIFEST, ROOT

ROWS = list(read_manifest(MANIFEST).itertuples())
REQUIRED = {
    "data/raw/pbmc.h5",
    "data/raw/pbmc_atac_peaks.bed",
    "data/raw/hg38.fa.gz",
    "data/raw/lambert_db.csv",
    "data/raw/jaspar_human_p1.json",
    "data/raw/Immune_All_Low.pkl",
    "data/raw/Immune_All_High.pkl",
    "data/raw/celltypist_immune_hierarchy.xlsx",
}


def test_manifest_lists_every_phase1_input():
    assert REQUIRED <= {r.file for r in ROWS}
    assert all(r.url.startswith("https://") for r in ROWS)


@pytest.mark.parametrize("row", ROWS, ids=[r.file for r in ROWS])
def test_file_matches_manifest(row):
    path = ROOT / row.file
    if not path.exists():
        pytest.skip(f"{row.file} not downloaded; run scripts/fetch_data.py")
    assert path.stat().st_size == row.size_bytes
    assert sha256(path) == row.sha256
