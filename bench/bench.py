import argparse
import json
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

D, H, NLAYER = 128, 4, 4
EXPLICIT_ATTN = False


def attend(q, k, v, mask=None):
    if not EXPLICIT_ATTN:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    # FlopCounterMode does not count the fused CPU SDPA kernel, so count with plain matmuls.
    s = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
    if mask is not None:
        s = s + mask
    return s.softmax(-1) @ v


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D)
        self.so = nn.Linear(D, D)
        self.cq = nn.Linear(D, D)
        self.ckv = nn.Linear(D, 2 * D)
        self.co = nn.Linear(D, D)
        self.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def heads(self, x):
        return x.unflatten(-1, (H, D // H)).transpose(-3, -2)

    def forward(self, x, tf_emb, key_idx, bias):
        q, k, v = self.qkv(self.n1(x)).chunk(3, -1)
        a = attend(self.heads(q), self.heads(k), self.heads(v))
        x = x + self.so(a.transpose(-3, -2).flatten(-2))
        # TF keys carry no per-cell content, so project the TF table once and gather.
        ck, cv = self.ckv(tf_emb)[key_idx].chunk(2, -1)
        q = self.cq(self.n2(x))
        a = attend(self.heads(q), self.heads(ck), self.heads(cv), bias)
        x = x + self.co(a.transpose(-3, -2).flatten(-2))
        return x + self.ff(self.n3(x))


class Model(nn.Module):
    def __init__(self, n_tf):
        super().__init__()
        self.tf_emb = nn.Embedding(n_tf + 1, D)
        self.layers = nn.ModuleList(Layer() for _ in range(NLAYER))
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, 1)

    def forward(self, tokens, key_idx, bias):
        x = tokens
        for layer in self.layers:
            x = layer(x, self.tf_emb.weight, key_idx, bias)
        return self.head(self.norm(x).mean(1)).squeeze(-1)


def make_batch(b, L, K, n_tf, dev):
    tokens = torch.randn(b, L, D, device=dev)
    n_real = torch.randint(1, K + 1, (b,), device=dev)
    n_real[0] = K
    key_idx = torch.randint(0, n_tf, (b, K + 1), device=dev)
    key_idx[:, -1] = n_tf
    expr = torch.log1p(torch.rand(b, K + 1, device=dev) * 10)
    pad = torch.arange(K + 1, device=dev)[None] >= n_real[:, None]
    pad[:, -1] = False
    expr[:, -1] = 0
    bias = expr.masked_fill(pad, float("-inf"))[:, None, None, :]
    y = torch.rand(b, device=dev)
    return tokens, key_idx, bias, y


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()


def time_steps(step, dev, warmup, n):
    for _ in range(warmup):
        step()
    sync(dev)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        step()
        sync(dev)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def bench_model(L, K, n_tf, dev, batches, warmup, n):
    out = []
    for b in batches:
        torch.manual_seed(0)
        m = Model(n_tf).to(dev)
        opt = torch.optim.Adam(m.parameters(), 1e-4)
        tokens, key_idx, bias, y = make_batch(b, L, K, n_tf, dev)

        def step():
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(m(tokens, key_idx, bias), y).backward()
            opt.step()

        try:
            t = time_steps(step, dev, warmup, n)
        except RuntimeError as e:
            out.append({"batch": b, "error": str(e)[:120]})
            break
        out.append({"batch": b, "step_s": t, "pairs_per_s": b / t})
        if len(out) > 1 and out[-1]["pairs_per_s"] < 0.97 * out[-2]["pairs_per_s"]:
            break
        del m, opt, tokens, key_idx, bias, y
        if dev == "mps":
            torch.mps.empty_cache()
    return out


def flops_per_pair(L, K, n_tf):
    global EXPLICIT_ATTN
    prev, EXPLICIT_ATTN = EXPLICIT_ATTN, True
    b = 512
    m = Model(n_tf)
    tokens, key_idx, bias, y = make_batch(b, L, K, n_tf, "cpu")
    with FlopCounterMode(display=False) as fc:
        F.binary_cross_entropy_with_logits(m(tokens, key_idx, bias), y).backward()
    EXPLICIT_ATTN = prev
    return fc.get_total_flops() / b


def conv_block(cin, cout, k, pool):
    layers = [nn.GELU(), nn.Conv1d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm1d(cout)]
    if pool > 1:
        layers.append(nn.MaxPool1d(pool, ceil_mode=True))
    return layers


def stem(n_tower, proj_dim=D):
    layers = conv_block(4, 288, 17, 3)
    c = 288
    for i in range(n_tower):
        nc = int(round(288 * 1.122 ** (i + 1)))
        layers += conv_block(c, nc, 5, 2)
        c = nc
    layers += conv_block(c, 256, 1, 1)
    layers.append(nn.Conv1d(256, proj_dim, 1))
    return nn.Sequential(*layers)


def bench_stem(n_tower, dev, batch, warmup, n):
    s = stem(n_tower).to(dev).eval()
    x = torch.randn(batch, 4, 1344, device=dev)
    with torch.no_grad():
        L = s(x).shape[-1]
        t = time_steps(lambda: s(x), dev, warmup, n)
    return {"n_tower": n_tower, "tokens": L, "batch": batch, "regions_per_s": batch / t}


class XChrom(nn.Module):
    def __init__(self, cell_vec=32):
        super().__init__()
        self.seq = stem(6, 256)
        self.dense = nn.Linear(7 * 256, cell_vec)
        self.cell = nn.Sequential(nn.LayerNorm(cell_vec), nn.Linear(cell_vec, 64), nn.ReLU(), nn.Linear(64, cell_vec))
        self.depth = nn.Linear(1, 1)

    def forward(self, seq, cells, depth):
        p = F.gelu(self.dense(F.gelu(self.seq(seq)).flatten(1)))
        c = self.cell(cells + 0.01 * torch.randn_like(cells))
        return p @ c.T + self.depth(depth[:, None]).squeeze(-1)


def bench_xchrom(n_cells, dev, batches, warmup, n):
    out = []
    for b in batches:
        m = XChrom().to(dev)
        opt = torch.optim.Adam(m.parameters(), 1e-2)
        seq = torch.randn(b, 4, 1344, device=dev)
        cells = torch.randn(n_cells, 32, device=dev)
        depth = torch.randn(n_cells, device=dev)
        y = (torch.rand(b, n_cells, device=dev) < 0.05).float()

        def step():
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(m(seq, cells, depth), y).backward()
            opt.step()

        t = time_steps(step, dev, warmup, n)
        out.append({"peaks_per_batch": b, "step_s": t, "pairs_per_s": b * n_cells / t})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--facts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--L", type=int, nargs="+", default=[7, 42])
    p.add_argument("--k", nargs="+", default=["cell_p90", "cell_max", "metacell_p90", "metacell_max"])
    p.add_argument("--batches", type=int, nargs="+", default=[512, 2048, 8192])
    p.add_argument("--skip-extras", action="store_true")
    p.add_argument("--sdpa", action="store_true")
    a = p.parse_args()
    global EXPLICIT_ATTN
    EXPLICIT_ATTN = not a.sdpa
    facts = json.load(open(a.facts))
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    n_tf = facts["tfs_final"]
    ks = {
        "cell_p90": int(facts["tf_keys_per_cell"]["p90"]),
        "cell_max": facts["tf_keys_per_cell"]["max"],
        "metacell_p90": int(facts["tf_keys_per_metacell"]["p90"]),
        "metacell_max": facts["tf_keys_per_metacell"]["max"],
    }
    res = {"explicit_attn": EXPLICIT_ATTN, "device": dev, "torch": torch.__version__, "n_tf": n_tf, "ks": ks, "runs": []}
    for L in a.L:
        for name in a.k:
            K = ks[name]
            r = {"L": L, "K_name": name, "K": K, "flops_per_pair": flops_per_pair(L, K, n_tf),
                 "sweep": bench_model(L, K, n_tf, dev, a.batches, 5, a.steps)}
            ok = [s for s in r["sweep"] if "pairs_per_s" in s]
            r["best"] = max(ok, key=lambda s: s["pairs_per_s"])
            res["runs"].append(r)
            print(L, name, K, f"{r['flops_per_pair']:.3e}", r["best"], flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
    if a.skip_extras:
        return
    res["stem"] = [bench_stem(6, dev, 256, 3, a.steps), bench_stem(3, dev, 256, 3, a.steps), bench_stem(4, dev, 256, 3, a.steps)]
    print(res["stem"], flush=True)
    s = stem(6)
    with FlopCounterMode(display=False) as fc:
        s(torch.randn(8, 4, 1344))
    res["stem_fwd_flops_per_region"] = fc.get_total_flops() / 8
    res["xchrom"] = bench_xchrom(facts["cells_qc"], dev, [32, 64, 128], 3, a.steps)
    print(res["xchrom"], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
