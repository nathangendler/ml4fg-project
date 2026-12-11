import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEQ_LEN = 1344
N_TOKENS = 28
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 4
OFFSET_CLIP = 1e-3


class GELU(nn.Module):
    def forward(self, x):
        return torch.sigmoid(1.702 * x) * x


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, kernel, pool):
        super().__init__()
        self.act = GELU()
        self.conv = nn.Conv1d(cin, cout, kernel, padding="same", bias=False)
        self.batch_norm = nn.BatchNorm1d(cout, eps=1e-3)
        self.pool = nn.MaxPool1d(pool, padding=(pool - 1) // 2)

    def forward(self, x):
        return self.pool(self.batch_norm(self.conv(self.act(x))))


def tower_filters(n_tower=4, init=288, mult=1.122):
    out, c = [], init
    for i in range(n_tower):
        c = int(round(c * mult)) if i > 0 else c
        out.append(c)
    return out


class Stem(nn.Module):
    """scBasset conv stem and tower, stopped after the fourth tower pool, projected to D_MODEL.

    seq: (R, SEQ_LEN, 4) one-hot. Returns (R, N_TOKENS, D_MODEL).
    """

    def __init__(self, d=D_MODEL):
        super().__init__()
        blocks, c = [ConvBlock(4, 288, 17, 3)], 288
        for nc in tower_filters():
            blocks.append(ConvBlock(c, nc, 5, 2))
            c = nc
        self.blocks = nn.Sequential(*blocks)
        self.act = GELU()
        self.proj = nn.Linear(c, d)

    def forward(self, seq):
        h = self.blocks(seq.transpose(1, 2))
        return self.proj(self.act(h.transpose(1, 2)))


def rope_tables(n, dh, base=10000.0):
    inv = base ** (-torch.arange(0, dh, 2, dtype=torch.float32) / dh)
    ang = torch.arange(n, dtype=torch.float32)[:, None] * inv[None]
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def rope(x, cos, sin):
    x1, x2 = x.chunk(2, -1)
    return x * cos.to(x.dtype) + torch.cat([-x2, x1], -1) * sin.to(x.dtype)


def heads(x, h):
    return x.unflatten(-1, (h, -1)).transpose(-3, -2)


def merge(x):
    return x.transpose(-3, -2).flatten(-2)


def modulate(x, norm, mod):
    x = norm(x)
    if mod is None:
        return x
    scale, shift = mod
    return x * (1 + scale) + shift


class Block(nn.Module):
    def __init__(self, d, h, cross, affine, dropout=0.0):
        super().__init__()
        self.h = h
        self.drop = nn.Dropout(dropout)
        self.norm_sa = nn.LayerNorm(d, elementwise_affine=affine)
        self.qkv = nn.Linear(d, 3 * d)
        self.sa_out = nn.Linear(d, d)
        self.cross = cross
        if cross:
            self.norm_ca = nn.LayerNorm(d, elementwise_affine=affine)
            self.ca_q = nn.Linear(d, d)
            self.ca_kv = nn.Linear(d, 2 * d)
            self.ca_out = nn.Linear(d, d)
        self.norm_ff = nn.LayerNorm(d, elementwise_affine=affine)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, cos, sin, tf_table=None, key_idx=None, mask=None, mods=(None, None), weights=None):
        """x: (M, R, L, D). Cross-attention keys: tf_table (n_tf + 1, D), key_idx (M, K), mask (M, 1, 1, K).

        If `weights` is a list, cross-attention is computed explicitly and its weights (M, H, R, L, K) are appended.
        """
        M, R, L, D = x.shape
        q, k, v = self.qkv(modulate(x, self.norm_sa, mods[0])).reshape(M * R, L, 3 * D).chunk(3, -1)
        q, k, v = heads(q, self.h), heads(k, self.h), heads(v, self.h)
        a = F.scaled_dot_product_attention(rope(q, cos, sin), rope(k, cos, sin), v)
        x = x + self.drop(self.sa_out(merge(a)).reshape(M, R, L, D))
        if self.cross:
            q = heads(self.ca_q(self.norm_ca(x)).reshape(M, R * L, D), self.h)
            k, v = self.ca_kv(tf_table)[key_idx].chunk(2, -1)
            k, v, mask = heads(k, self.h), heads(v, self.h), mask.to(q.dtype)
            if weights is None:
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            else:
                w = (q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5 + mask).softmax(-1)
                weights.append(w.unflatten(2, (R, L)))
                a = w @ v
            x = x + self.drop(self.ca_out(merge(a)).reshape(M, R, L, D))
        return x + self.drop(self.ff(modulate(x, self.norm_ff, mods[1])))


def build_keys(expr, multiple=8):
    """Keys for each unit from dense expr (M, n_tf) of log1p(CP10k).

    Returns key_idx (M, K) and key_bias (M, K): position 0 is the null key (index n_tf, bias 0),
    then each expressed TF with its expression as bias, then padding (bias -inf). K is a multiple of `multiple`.
    """
    M, n_tf = expr.shape
    nz = expr > 0
    n = nz.sum(1)
    k = -(-(int(n.max()) + 1) // multiple) * multiple
    order = torch.argsort((~nz).to(torch.int8), dim=1, stable=True)[:, : k - 1]
    order = F.pad(order, (0, k - 1 - order.shape[1]))
    real = torch.arange(k - 1, device=expr.device)[None] < n[:, None]
    idx = torch.where(real, order, n_tf)
    bias = torch.where(real, expr.gather(1, order), float("-inf"))
    null_idx = torch.full((M, 1), n_tf, dtype=idx.dtype, device=expr.device)
    return torch.cat([null_idx, idx], 1), torch.cat([torch.zeros_like(bias[:, :1]), bias], 1)


def region_offsets(obs_train):
    """Per region of `obs_train` (training metacells, regions) fraction open: the mean over training metacells, one
    weight per metacell, clipped to [OFFSET_CLIP, 1 - OFFSET_CLIP], and its logit, both float32 (regions,). The mean
    head's target is the clipped mean, so a region never open in training does not pull it toward minus infinity."""
    mean = np.clip(np.asarray(obs_train, np.float64).mean(0), OFFSET_CLIP, 1 - OFFSET_CLIP)
    return mean.astype(np.float32), np.log(mean / (1 - mean)).astype(np.float32)


def mean_head(d):
    """Sequence-only region-mean head of a deviation model: (regions, d) pooled sequence features -> (regions, 1)."""
    return nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))


def deviation_output(d, mean, offset):
    """A deviation model's (logits, mean logits): `offset` (regions,) plus the deviation d (units, regions), with the
    mean head's own logits standing in where the caller passes no offset."""
    return d + (mean if offset is None else offset), mean


def loss(logits, frac_open):
    """BCE with logits against the fraction of member cells open, computed in fp32."""
    return F.binary_cross_entropy_with_logits(logits.float(), frac_open.float())


def weights_by_tf(w, key_idx, n_tf):
    """Map cross-attention weights (M, H, R, L, K) by key position to (M, H, R, L, n_tf + 1) by TF index.

    Column n_tf is the null key; padding positions carry zero weight.
    """
    idx = key_idx[:, None, None, None, :].expand_as(w)
    return w.new_zeros(*w.shape[:-1], n_tf + 1).scatter_add_(-1, idx, w)


class Trunk(nn.Module):
    """With `deviation`, the trunk output is a deviation added to a per-region offset, and `run` returns (logits, mean
    logits (R,)) from `deviation_output`: the head starts at zero, so a fresh model predicts the offset, and a
    sequence-only mean head on the mean-pooled stem tokens supplies the offset for regions without one."""

    def __init__(self, cross, affine, d=D_MODEL, h=N_HEADS, n_layers=N_LAYERS, dropout=0.0, deviation=False):
        super().__init__()
        self.deviation = deviation
        self.stem = Stem(d)
        self.blocks = nn.ModuleList(Block(d, h, cross, affine, dropout) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d, elementwise_affine=affine)
        self.head = nn.Linear(d, 1)
        if deviation:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            self.mean_head = mean_head(d)
        cos, sin = rope_tables(N_TOKENS, d // h)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def run(self, seq, n_units, mods=None, offset=None, **cross_kw):
        assert offset is None or self.deviation, "only a deviation model takes an offset"
        tokens = self.stem(seq)
        x = tokens[None].expand(n_units, -1, -1, -1)
        mods = mods or [(None, None)] * len(self.blocks) + [None]
        for block, m in zip(self.blocks, mods):
            x = block(x, self.cos, self.sin, mods=m, **cross_kw)
        out = self.head(modulate(x, self.norm, mods[-1]).mean(2)).squeeze(-1)
        if not self.deviation:
            return out
        return deviation_output(out, self.mean_head(tokens.mean(1)).squeeze(-1), offset)


class CrossAttnModel(Trunk):
    """Main model. forward(seq (R, SEQ_LEN, 4), key_idx (M, K), key_bias (M, K)) -> logits (M, R); with
    `deviation`, forward(..., offset (R,) or None) -> (logits (M, R), mean logits (R,))."""

    def __init__(self, n_tf, **kw):
        super().__init__(cross=True, affine=True, **kw)
        self.tf_emb = nn.Embedding(n_tf + 1, self.head.in_features)

    def forward(self, seq, key_idx, key_bias, weights=None, offset=None):
        mask = key_bias[:, None, None, :]
        return self.run(seq, key_idx.shape[0], offset=offset, tf_table=self.tf_emb.weight, key_idx=key_idx, mask=mask,
                        weights=weights)

    @torch.no_grad()
    def cross_attention(self, seq, key_idx, key_bias):
        """Inference only. Returns logits (M, R) and per-layer cross-attention weights (M, H, R, L, K) by key position."""
        assert not self.training, "cross_attention is inference-only: call model.eval() first (train mode updates BatchNorm stats)"
        weights = []
        return self.forward(seq, key_idx, key_bias, weights=weights), weights


class AdaLNModel(Trunk):
    """adaLN control. forward(seq (R, SEQ_LEN, 4), expr (M, n_tf) log1p(CP10k)) -> logits (M, R); with `deviation`,
    forward(..., offset (R,) or None) -> (logits (M, R), mean logits (R,))."""

    def __init__(self, n_tf, d=D_MODEL, **kw):
        super().__init__(cross=False, affine=False, d=d, **kw)
        self.n_norms = 2 * len(self.blocks) + 1
        self.cond = nn.Sequential(nn.Linear(n_tf, d), nn.GELU(), nn.Linear(d, self.n_norms * 2 * d))
        nn.init.zeros_(self.cond[-1].weight)
        nn.init.zeros_(self.cond[-1].bias)

    def forward(self, seq, expr, offset=None):
        M, d = expr.shape[0], self.head.in_features
        c = self.cond(expr).view(M, self.n_norms, 2, 1, 1, d)
        pairs = [(c[:, i, 0], c[:, i, 1]) for i in range(self.n_norms)]
        mods = [(pairs[2 * i], pairs[2 * i + 1]) for i in range(len(self.blocks))] + [pairs[-1]]
        return self.run(seq, M, mods=mods, offset=offset)
