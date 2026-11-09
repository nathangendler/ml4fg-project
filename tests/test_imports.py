import importlib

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


def test_mps_available():
    assert torch.backends.mps.is_available()
    x = torch.ones(4, device="mps")
    assert (x * 2).sum().item() == 8.0
