import subprocess
import time

import pytest

from ml4fg.paths import FIGURES, PROCESSED, ROOT

EXPECTED = {
    "counts_after_filters.png",
    "sparsity.png",
    "umap_cell_type.png",
    "umap_markers.png",
    "metacell_sizes.png",
    "tf_keys_cell_vs_metacell.png",
}


@pytest.mark.skipif(not (PROCESSED / "folds" / "fold3" / "fold.json").exists(), reason="run make data")
def test_make_figures_regenerates_every_figure():
    start = time.time()
    subprocess.run(["make", "figures"], cwd=ROOT, check=True, capture_output=True)
    pngs = {p.name: p.stat().st_mtime for p in FIGURES.glob("*.png")}
    assert set(pngs) == EXPECTED
    assert all(t >= start for t in pngs.values())
