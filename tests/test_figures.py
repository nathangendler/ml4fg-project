import subprocess
import time

import pytest

from ml4fg.paths import FIGURES, PROCESSED, ROOT, fold_root

EXPECTED = {
    "counts_after_filters.png",
    "sparsity.png",
    "umap_cell_type.png",
    "umap_markers.png",
    "metacell_sizes.png",
    "tf_keys_cell_vs_metacell.png",
}


@pytest.mark.skipif(not (PROCESSED / "folds" / "fold3" / "fold.json").exists(), reason="run make data")
@pytest.mark.skipif(not (fold_root("v2", 10, 1) / "metacells.h5ad").exists(), reason="run scripts/pbmc_data_v2.py")
def test_make_figures_regenerates_every_figure():
    start = time.time()
    subprocess.run(["make", "figures"], cwd=ROOT, check=True, capture_output=True)
    pngs = {p.name: p.stat().st_mtime for p in FIGURES.glob("*.png")}
    assert set(pngs) == EXPECTED
    assert all(t >= start for t in pngs.values())
    overview = [ROOT / "figures" / "final" / f"data_overview.{ext}" for ext in ("pdf", "png")]
    assert all(p.stat().st_mtime >= start for p in overview)
