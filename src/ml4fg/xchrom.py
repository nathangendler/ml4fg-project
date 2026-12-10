import h5py
import numpy as np
import torch
import torch.nn as nn

from ml4fg.manifest import sha256
from ml4fg.model import GELU, SEQ_LEN, ConvBlock, deviation_output, mean_head
from ml4fg.paths import RAW

SHIFT_MAX = 3
SHIFT_PAD = 0.25
EMBED = 32
NOISE = 0.01
DROPOUT = 0.2
WEIGHTS = RAW / "xchrom" / "2_cross_samples" / "E1000best_model.h5"
WEIGHTS_SHA256 = "e398eee92225428fb8bdd61239d05ccf28567ee3b175c3f5537bf03614d34893"


def checked_weights():
    """The extracted Zenodo `2_cross_samples` checkpoint, after checking its SHA-256."""
    assert sha256(WEIGHTS) == WEIGHTS_SHA256, f"{WEIGHTS.name}: SHA-256 differs from the zip member"
    return WEIGHTS


def keras_tower_filters():
    """Keras `conv_tower(filters_init=288, filters_mult=1.122, repeat=6)` channels: a running float filter count,
    rounded once per block."""
    out, c = [], 288.0
    for _ in range(6):
        out.append(int(np.round(c)))
        c *= 1.122
    return out


def keras_block(cin, cout, kernel, pool):
    block = ConvBlock(cin, cout, kernel, pool)
    # Keras pools with padding="same", which adds nothing when the length divides the pool (true for 1344);
    # scvi's ConvBlock pads (pool - 1) // 2, which shifts every window of the first pool by one base.
    block.pool = nn.MaxPool1d(pool)
    return block


def augment(seq):
    """XChrom's training augmentation, one draw per batch: reverse complement with p = 0.5, then a shift in [-3, 3] padded with 0.25."""
    if torch.rand(()) > 0.5:
        seq = seq.flip(1, 2)
    shift = int(torch.randint(-SHIFT_MAX, SHIFT_MAX + 1, ()))
    if shift > 0:
        seq = torch.cat([seq.new_full((seq.shape[0], shift, 4), SHIFT_PAD), seq[:, :-shift]], 1)
    elif shift < 0:
        seq = torch.cat([seq[:, -shift:], seq.new_full((seq.shape[0], -shift, 4), SHIFT_PAD)], 1)
    return seq


class XChrom(nn.Module):
    """PyTorch port of XChrom's `XChrom_model`.

    forward(seq (R, SEQ_LEN, 4) one-hot, cells (M, n_in), depth (M,) if `depth`) -> logits (M, R).
    Train mode applies XChrom's sequence augmentation, dense dropout and cell-input noise, drawn per
    (region, metacell, feature) because Keras adds it after broadcasting the cells to every peak of the batch.
    With `deviation` (not in XChrom), forward(..., offset (R,) or None) -> (logits (M, R), mean logits (R,)) as in
    `model.Trunk`: the last cell-embedding layer starts at zero, so a fresh model predicts the offset, and a mean head
    on the peak embedding supplies the offset for regions without one.
    """

    def __init__(self, n_in, depth=False, deviation=False):
        super().__init__()
        self.deviation = deviation
        blocks, c = [keras_block(4, 288, 17, 3)], 288
        for nc in keras_tower_filters():
            blocks.append(keras_block(c, nc, 5, 2))
            c = nc
        blocks.append(keras_block(c, 256, 1, 1))
        self.tower = nn.Sequential(*blocks)
        n_pos = SEQ_LEN // 3 // 2 ** (len(blocks) - 2)
        self.act = GELU()
        self.dense = nn.Linear(n_pos * 256, EMBED, bias=False)
        self.dense_norm = nn.BatchNorm1d(EMBED, eps=1e-3)
        self.dropout = nn.Dropout(DROPOUT)
        self.cell = nn.Sequential(nn.LayerNorm(n_in, eps=1e-3), nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, EMBED))
        self.depth = nn.Linear(1, 1) if depth else None
        assert not (depth and deviation), "a deviation model has no depth term"
        if deviation:
            zero_cell_output(self)
            self.mean_head = mean_head(EMBED)

    def peak_embedding(self, seq):
        if self.training:
            seq = augment(seq)
        h = self.act(self.tower(seq.transpose(1, 2))).transpose(1, 2).flatten(1)
        return self.act(self.dropout(self.dense_norm(self.dense(h))))

    def forward(self, seq, cells, depth=None, offset=None):
        assert offset is None or self.deviation, "only a deviation model takes an offset"
        peaks = self.peak_embedding(seq)
        if self.training:
            noisy = cells + NOISE * torch.randn(len(peaks), *cells.shape, device=cells.device)
            logits = torch.einsum("rmd,rd->mr", self.cell(noisy), peaks)
        else:
            logits = self.cell(cells) @ peaks.T
        if self.depth is not None:
            logits = logits + self.depth(depth[:, None])
        if not self.deviation:
            return logits
        return deviation_output(logits, self.mean_head(peaks).squeeze(-1), offset)


def zero_cell_output(model: XChrom) -> None:
    """A deviation model's starting deviation is zero: the last cell-embedding layer starts at zero."""
    nn.init.zeros_(model.cell[-1].weight)
    nn.init.zeros_(model.cell[-1].bias)


def load_keras_weights(model: XChrom, path) -> None:
    """Copy weights from an `XChrom_model` Keras HDF5 checkpoint (`save_weights`, layer names as Keras assigns them)."""
    with h5py.File(path, "r") as f:

        def w(layer, name):
            return torch.from_numpy(np.asarray(f[layer][layer][f"{name}:0"]))

        def bn(module, layer):
            module.weight.data.copy_(w(layer, "gamma"))
            module.bias.data.copy_(w(layer, "beta"))
            module.running_mean.copy_(w(layer, "moving_mean"))
            module.running_var.copy_(w(layer, "moving_variance"))

        for i, block in enumerate(model.tower):
            sfx = f"_{i}" if i else ""
            block.conv.weight.data.copy_(w(f"conv1d{sfx}", "kernel").permute(2, 1, 0))
            bn(block.batch_norm, f"batch_normalization{sfx}")
        model.dense.weight.data.copy_(w("dense", "kernel").T)
        bn(model.dense_norm, f"batch_normalization_{len(model.tower)}")
        norm, lin1, _, lin2 = model.cell
        norm.weight.data.copy_(w("layer_normalization", "gamma"))
        norm.bias.data.copy_(w("layer_normalization", "beta"))
        lin1.weight.data.copy_(w("dense_1", "kernel").T)
        lin1.bias.data.copy_(w("dense_1", "bias"))
        lin2.weight.data.copy_(w("final_cellembed", "kernel").T)
        lin2.bias.data.copy_(w("final_cellembed", "bias"))
        if model.depth is not None:
            model.depth.weight.data.copy_(w("dense_2", "kernel").T)
            model.depth.bias.data.copy_(w("dense_2", "bias"))
