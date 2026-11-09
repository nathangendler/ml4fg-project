import importlib
import sys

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
