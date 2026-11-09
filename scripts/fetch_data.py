import gzip
import shutil
import subprocess

from ml4fg.manifest import read_manifest, sha256
from ml4fg.paths import MANIFEST, RAW, ROOT

for row in read_manifest(MANIFEST).itertuples():
    path = ROOT / row.file
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sSfL", "-o", str(path), row.url], check=True)
    assert path.stat().st_size == row.size_bytes, f"{row.file}: size differs from manifest"
    assert sha256(path) == row.sha256, f"{row.file}: SHA-256 differs from manifest"
    print("ok", row.file)

fasta = RAW / "hg38.fa"
if not fasta.exists():
    with gzip.open(RAW / "hg38.fa.gz", "rb") as src, open(fasta, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 24)
    print("decompressed", fasta.name)
