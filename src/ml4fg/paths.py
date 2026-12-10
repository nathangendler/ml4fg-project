from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed" / "pbmc"
RESULTS = ROOT / "results" / "phase1"
FIGURES = ROOT / "figures" / "phase1"
MANIFEST = ROOT / "data_manifest.tsv"


def fold_root(version: str, size: int, fold: int) -> Path:
    """Self-contained directory of one fold at one metacell size. v1 keeps its shared layout under PROCESSED."""
    assert version != "v1", "v1 is read with load_fold(k) and no root"
    return ROOT / "data" / "processed" / f"pbmc_{version}" / f"size{size}" / f"fold{fold}"
