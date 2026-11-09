import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ml4fg.paths import ROOT
from ml4fg.seqs import one_hot
from ml4fg.xchrom import WEIGHTS, XChrom, augment, checked_weights, keras_tower_filters, load_keras_weights

FIXTURE = ROOT / "tests" / "data" / "xchrom_tf_logits.npz"
PARITY = ROOT / "results" / "phase2" / "xchrom_parity.json"


def seqs(r, seed=0):
    g = torch.Generator().manual_seed(seed)
    return F.one_hot(torch.randint(0, 4, (r, 1344), generator=g), 4).float()


def test_keras_tower_rounds_a_running_float_once_per_block():
    assert keras_tower_filters() == [288, 323, 363, 407, 456, 512]


def test_eval_forward_shape_and_depth_term():
    torch.manual_seed(0)
    m = XChrom(30, depth=True).eval()
    s, c = seqs(5), torch.randn(7, 30)
    with torch.no_grad():
        m.depth.weight.fill_(2.0)
        m.depth.bias.fill_(-1.0)
        a = m(s, c, torch.zeros(7))
        b = m(s, c, torch.ones(7))
        again = m(s, c, torch.ones(7))
    assert a.shape == (7, 5)
    torch.testing.assert_close(b - a, torch.full((7, 5), 2.0))
    assert torch.equal(b, again)


def test_train_mode_cell_noise_is_drawn_per_region():
    torch.manual_seed(0)
    m = XChrom(30).train()
    m.dropout.p = 0.0
    s = seqs(3)
    s[2] = s[0]
    logits = m(s, torch.randn(5, 30))
    assert logits[:, 0].abs().max() > 1e-3
    assert not torch.allclose(logits[:, 0], logits[:, 2])
    m.eval()
    with torch.no_grad():
        logits = m(s, torch.randn(5, 30))
    torch.testing.assert_close(logits[:, 0], logits[:, 2])


def test_augment_is_reverse_complement_and_or_shift_with_quarter_padding():
    s = "ACGTTGCAAC" * 134 + "ACGT"
    x = torch.from_numpy(one_hot(s)).float()[None]
    rc = torch.from_numpy(one_hot(s[::-1].translate(str.maketrans("ACGT", "TGCA")))).float()[None]
    pad = torch.full((1, 3, 4), 0.25)
    expected = {
        "id": x, "rc": rc,
        "x+3": torch.cat([pad, x[:, :-3]], 1), "x-3": torch.cat([x[:, 3:], pad], 1),
        "rc+3": torch.cat([pad, rc[:, :-3]], 1),
    }
    seen = set()
    torch.manual_seed(0)
    for _ in range(300):
        y = augment(x)
        assert y.shape == x.shape
        seen |= {k for k, v in expected.items() if torch.equal(y, v)}
    assert seen == set(expected)


@pytest.mark.skipif(not WEIGHTS.exists(), reason="XChrom weights absent (data/raw/xchrom/2_cross_samples/E1000best_model.h5); run scripts/fetch_data.py to run the port against the TensorFlow logits")
def test_port_matches_committed_tensorflow_logits():
    """64 sequences (32 random, 32 PBMC) from the parity run, with the original model's logits."""
    m = XChrom(32, depth=True)
    load_keras_weights(m, checked_weights())
    m.eval()
    f = np.load(FIXTURE)
    assert f["seq"].shape == (64, 1344, 4) and f["logits"].shape == (64, 64)
    with torch.no_grad():
        ours = m(torch.from_numpy(f["seq"]).float(), torch.from_numpy(f["cells"]), torch.from_numpy(f["depth"])).T.numpy()
    assert np.abs(ours - f["logits"]).max() < 1e-4


def test_recorded_parity_passes():
    r = json.loads(PARITY.read_text())
    assert r["tf_version"] == "2.6.0"
    assert all(v["n_sequences"] == 1000 for v in r["inputs"].values())
    assert r["max_abs_logit_diff"] < 1e-4 and r["pass"]
