"""Step 4.2: numbered checkpoint files in a local directory, with an optional copy to a GCS prefix."""
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

KEEP = 2
EVERY_SECONDS = 15 * 60
GSUTIL_SECONDS = 300


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "mps": torch.mps.get_rng_state() if torch.backends.mps.is_available() else None}


def set_rng_state(state: dict):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    if state.get("mps") is not None and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"])


def gsutil(*args) -> bool:
    """Runs gsutil; a nonzero exit, a run over GSUTIL_SECONDS or a missing gsutil is printed and returns False."""
    try:
        code = subprocess.run(["gsutil", "-q", *args], timeout=GSUTIL_SECONDS).returncode
    except (OSError, subprocess.TimeoutExpired) as e:
        code = repr(e)
    if code:
        print(f"gsutil {args[0]} failed: {code}", file=sys.stderr, flush=True)
    return not code


def gsutil_copy(prefix: str):
    """A `Checkpoints` mirror that copies each new file to `prefix` (gs://bucket/dir) and, once that copy succeeded,
    removes the dropped ones there, so failed copies never leave the bucket without a checkpoint. A failed copy is
    printed and training goes on with the local file."""

    def mirror(path: Path, dropped: list):
        if gsutil("cp", str(path), f"{prefix}/{path.name}") and dropped:
            gsutil("rm", *(f"{prefix}/{p.name}" for p in dropped))

    return mirror


def fsync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Checkpoints:
    """`save` writes `<directory>/<name>-<n>.pt`, n one past the newest, through a temporary file that is fsynced
    before the rename (and the directory after it), so a crash never leaves a partial file under a checkpoint name;
    it keeps the newest KEEP files and hands the new file and the dropped ones to `mirror`. `latest` returns the newest
    file that loads, or None."""

    def __init__(self, directory, name="ckpt", mirror=None):
        self.dir, self.name, self.mirror = Path(directory), name, mirror

    def files(self) -> list:
        found = ((p.stem.rpartition("-")[2], p) for p in self.dir.glob(f"{self.name}-*.pt"))
        return [p for _, p in sorted((int(n), p) for n, p in found if n.isdigit())]

    def save(self, state: dict) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        files = self.files()
        n = int(files[-1].stem.rpartition("-")[2]) + 1 if files else 0
        path = self.dir / f"{self.name}-{n:06d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        fsync(tmp)
        os.replace(tmp, path)
        fsync(self.dir)
        dropped = files[: max(0, len(files) + 1 - KEEP)]
        for p in dropped:
            p.unlink()
        if self.mirror is not None:
            self.mirror(path, dropped)
        return path

    def latest(self):
        for p in reversed(self.files()):
            try:
                return torch.load(p, map_location="cpu", weights_only=False)
            except Exception as e:
                print(f"skipping {p.name}: {e!r}", file=sys.stderr, flush=True)
        return None
