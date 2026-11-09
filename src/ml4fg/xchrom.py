import h5py
import numpy as np
import torch
import torch.nn as nn

from ml4fg.model import GELU, SEQ_LEN, ConvBlock

SHIFT_MAX = 3
SHIFT_PAD = 0.25


def keras_tower_filters(init=288, mult=1.122, repeat=6):
    """Keras `conv_tower` channels: a running float filter count, rounded once per block."""
    out, c = [], float(init)
    for _ in range(repeat):
        out.append(int(np.round(c)))
        c *= mult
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
    Train mode applies XChrom's sequence augmentation, cell-input noise and dense dropout.
    """

    def __init__(self, n_in, d=32, depth=False, noise=0.01, dropout=0.2):
        super().__init__()
        blocks, c = [keras_block(4, 288, 17, 3)], 288
        for nc in keras_tower_filters():
            blocks.append(keras_block(c, nc, 5, 2))
            c = nc
        blocks.append(keras_block(c, 256, 1, 1))
        self.tower = nn.Sequential(*blocks)
        n_pos = SEQ_LEN // 3 // 2 ** (len(blocks) - 2)
        self.act = GELU()
        self.dense = nn.Linear(n_pos * 256, d, bias=False)
        self.dense_norm = nn.BatchNorm1d(d, eps=1e-3)
        self.dropout = nn.Dropout(dropout)
        self.noise = noise
        self.cell = nn.Sequential(nn.LayerNorm(n_in, eps=1e-3), nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, d))
        self.depth = nn.Linear(1, 1) if depth else None

    def peak_embedding(self, seq):
        if self.training:
            seq = augment(seq)
        h = self.act(self.tower(seq.transpose(1, 2))).transpose(1, 2).flatten(1)
        return self.act(self.dropout(self.dense_norm(self.dense(h))))

    def cell_embedding(self, cells):
        if self.training and self.noise:
            cells = cells + self.noise * torch.randn_like(cells)
        return self.cell(cells)

    def forward(self, seq, cells, depth=None):
        logits = self.cell_embedding(cells) @ self.peak_embedding(seq).T
        if self.depth is not None:
            logits = logits + self.depth(depth[:, None])
        return logits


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
