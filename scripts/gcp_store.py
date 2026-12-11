"""The object store the VM driver and the collector share: a `gs://bucket/prefix` through gsutil, or a local
directory (any other path) that stands in for the bucket in local smokes. Keys are '/'-separated relative paths."""
import shutil
import subprocess
from pathlib import Path

GSUTIL_SECONDS = 600


class LocalStore:
    def __init__(self, root):
        self.root = Path(root)

    def put(self, path, key):
        target = self.root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".part")
        shutil.copyfile(path, temporary)
        temporary.replace(target)

    def get(self, key, path):
        """Copy `key` to `path`; False when the object does not exist."""
        source = self.root / key
        if not source.is_file():
            return False
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)
        return True

    def list(self, prefix):
        """Every key that starts with `prefix`, as `gsutil ls <prefix>**` lists them."""
        base = self.root / prefix
        start = base if prefix.endswith("/") else base.parent
        if not start.is_dir():
            return []
        keys = (str(p.relative_to(self.root)) for p in start.rglob("*") if p.is_file())
        return sorted(k for k in keys if k.startswith(prefix))

    def delete(self, key):
        (self.root / key).unlink(missing_ok=True)


class GcsStore:
    def __init__(self, url):
        self.url = url.rstrip("/")

    def _gsutil(self, *args, missing_ok=False):
        done = subprocess.run(["gsutil", "-q", *args], capture_output=True, text=True, timeout=GSUTIL_SECONDS)
        missing = "matched no objects" in done.stderr or "No URLs matched" in done.stderr
        if done.returncode and not (missing_ok and missing):
            raise RuntimeError(f"gsutil {args[0]} failed ({done.returncode}): {done.stderr.strip()[-500:]}")
        return done

    def put(self, path, key):
        self._gsutil("cp", str(path), f"{self.url}/{key}")

    def get(self, key, path):
        if key not in self.list(key):
            return False
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._gsutil("cp", f"{self.url}/{key}", str(path))
        return True

    def list(self, prefix):
        out = self._gsutil("ls", f"{self.url}/{prefix}**", missing_ok=True).stdout
        return sorted(line[len(self.url) + 1:] for line in out.splitlines() if line.startswith(self.url + "/"))

    def delete(self, key):
        self._gsutil("rm", f"{self.url}/{key}", missing_ok=True)


def open_store(url):
    return GcsStore(url) if url.startswith("gs://") else LocalStore(url)
