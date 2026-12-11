import importlib
import subprocess
import sys
from pathlib import Path

import pytest
import torch

PACKAGES = [
    "numpy",
    "scipy",
    "pandas",
    "scanpy",
    "anndata",
    "leidenalg",
    "igraph",
    "sklearn",
    "pyfaidx",
    "h5py",
    "celltypist",
    "scrublet",
    "scvi",
    "matplotlib",
    "ml4fg",
]


@pytest.mark.parametrize("name", PACKAGES)
def test_import(name):
    importlib.import_module(name)


@pytest.mark.skipif(sys.platform != "darwin", reason="MPS exists only on macOS")
def test_mps_available():
    assert torch.backends.mps.is_available()
    x = torch.ones(4, device="mps")
    assert (x * 2).sum().item() == 8.0


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the CUDA VM runs Linux")
def test_cuda_available():
    assert torch.cuda.is_available()
    x = torch.ones(4, device="cuda")
    assert (x * 2).sum().item() == 8.0


MODAL_MODULES = ["ml4fg.folds", "ml4fg.train", "ml4fg.train_xchrom", "ml4fg.final_runs", "ml4fg.final_eval",
                 "ml4fg.final_inference", "ml4fg.grid", "ml4fg.final_v2", "ml4fg.interpretation.spec"]


def test_modal_modules_import_without_scanpy():
    """The Modal images install no scanpy, so the modules they import must not import it at module level. `-I`
    keeps the editable install's path, so the subprocess puts this test's own src first and checks it imported
    from there: in a worktree or an exported copy it checks that tree, not the main checkout."""
    src = Path(__file__).resolve().parents[1] / "src"
    code = (f"import importlib, sys; sys.path.insert(0, {str(src)!r}); sys.modules['scanpy'] = None\n"
            f"import ml4fg; assert ml4fg.__file__ == {str(src / 'ml4fg' / '__init__.py')!r}, ml4fg.__file__\n"
            + "".join(f"importlib.import_module({m!r})\n" for m in MODAL_MODULES))
    run = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
