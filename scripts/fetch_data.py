import gzip
import shutil
import subprocess
import zipfile

from ml4fg.manifest import check, read_manifest
from ml4fg.paths import RAW, ROOT
from ml4fg.xchrom import checked_weights

for row in read_manifest().itertuples():
    path = ROOT / row.file
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        subprocess.run(["curl", "-sSfL", "-o", str(part), row.url], check=True)
        check(part, row.size_bytes, row.sha256)
        part.rename(path)
    check(path, row.size_bytes, row.sha256)
    print("ok", row.file)

fasta = RAW / "hg38.fa"
if not fasta.exists():
    part = fasta.with_name(fasta.name + ".part")
    with gzip.open(RAW / "hg38.fa.gz", "rb") as src, open(part, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 24)
    part.rename(fasta)
    print("decompressed", fasta.name)

xchrom = RAW / "xchrom" / "2_cross_samples"
if not xchrom.exists():
    part = xchrom.with_name(xchrom.name + ".part")
    with zipfile.ZipFile(RAW / "xchrom" / "2_cross_samples.zip") as z:
        z.extractall(part)
    (part / xchrom.name).rename(xchrom)
    part.rmdir()
    print("extracted", xchrom.name)
checked_weights()
print("ok", xchrom.name)
