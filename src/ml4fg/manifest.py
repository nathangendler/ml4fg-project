import hashlib
from pathlib import Path

import pandas as pd

from ml4fg.paths import MANIFEST, ROOT


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(path: Path = MANIFEST) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype={"size_bytes": "int64"})


def check(path: Path, size_bytes: int, digest: str) -> None:
    assert path.stat().st_size == size_bytes, f"{path.name}: size differs from manifest"
    assert sha256(path) == digest, f"{path.name}: SHA-256 differs from manifest"


def verified(file: str) -> Path:
    """Path of a manifest file after checking its size and SHA-256."""
    row = read_manifest().set_index("file").loc[file]
    path = ROOT / file
    check(path, int(row.size_bytes), row.sha256)
    return path
