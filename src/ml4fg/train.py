"""Steps 3.1 and 4.3: train the cross-attention model or the adaLN control on metacells.

Each batch is REGIONS x UNITS training (metacell, region) pairs. `Trunk.run` runs the stem once on the batch's
regions and expands its tokens across units. A run stops at its pairs ceiling or, given a patience, when BCE on
validation metacells x chr16 stops improving. Before each evaluation the stem BatchNorm statistics are recomputed
on a fixed set of training regions. Given `Checkpoints`, a run saves its full state at every evaluation and every
EVERY_SECONDS of wall time, and a new Trainer resumes it with `load_state_dict(checkpoints.latest())` (step 4.2)."""
import copy
import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from ml4fg import metrics as M
from ml4fg.checkpoint import EVERY_SECONDS, rng_state, set_rng_state
from ml4fg.grid import grid_cell
from ml4fg.model import CrossAttnModel, build_keys, region_offsets
from ml4fg.model import loss as bce_loss
from ml4fg.train_xchrom import cell_inputs
from ml4fg.xchrom import augment as xchrom_augment

REGIONS, UNITS = 16, 64
PER_BATCH = REGIONS * UNITS
LR, WEIGHT_DECAY, CLIP_NORM = 1e-3, 0.01, 1.0
WARMUP_STEPS, PLATEAU_EVALS, MIN_LR = 1000, 3, 1e-5
BN_REGIONS, BN_SEED = 1024, 0
PAIRS_PER_FORWARD = 2048


@dataclass
class Pairs:
    """Units x regions on one device: seqs (R, 1344, 4) uint8 one-hot, y (M, R) fraction open, expr (M, n_tf) log1p(CP10k).
    Where the regions have training ATAC, `mean` and `offset` (R,) are their training-metacell mean and offset
    (`region_offsets`); a deviation model adds `offset`, or its mean head's logits where it is None."""
    seqs: torch.Tensor
    y: torch.Tensor
    expr: torch.Tensor
    mean: torch.Tensor | None = None
    offset: torch.Tensor | None = None

    @classmethod
    def of(cls, seqs, y, expr, dev, obs_train=None):
        """With `obs_train` (training metacells, regions), the regions' mean and offset come from it."""
        t = lambda a, dtype: torch.as_tensor(np.asarray(a), dtype=dtype, device=dev)
        stats = (None, None) if obs_train is None else (t(a, torch.float32) for a in region_offsets(obs_train))
        return cls(t(seqs, torch.uint8), t(y, torch.float32), t(expr, torch.float32), *stats)


def small_run_data(fold, chrom: str, dev) -> dict:
    """Step 3.2 inputs: training metacells x `chrom`'s regions (train), validation metacells x chr16 (checkpoint
    selection), validation metacells x `chrom`'s regions (gate), with each unit's own log1p(CP10k) TF input."""
    mc, seqs = fold["metacells"], fold["sequences"]
    cell = grid_cell(fold, "val_metacells_x_train_chroms")
    stop = grid_cell(fold, "val_metacells_x_chr16")
    cols = np.where(cell.regions)[0]
    on = np.where(fold["regions"]["chrom"].to_numpy()[cols] == chrom)[0]
    assert len(on), f"{chrom} is not a train chromosome"
    expr = cell_inputs(mc, "tf", mc.obs["split"].to_numpy() == "train")
    return {
        "cell": cell,
        "regions": on,
        "train": Pairs.of(seqs[cols[on]], cell.obs_train[:, on], expr[cell.train_units], dev),
        "chr16": Pairs.of(seqs[stop.regions], stop.obs, expr[stop.units], dev),
        "gate": Pairs.of(seqs[cols[on]], cell.obs[:, on], expr[cell.units], dev),
    }


def fold_data(fold, dev, n_regions=None, seed=0) -> dict:
    """Step 4.3 inputs: training metacells x the train-chromosome regions (train), validation metacells x chr16
    (checkpoint selection) and validation metacells x the same train-chromosome regions (val, scored at the end), each
    unit with its own log1p(CP10k) TF input. With `n_regions`, a smoke test keeps that many train-chromosome and that
    many chr16 regions, drawn with `default_rng(seed)`. `train` and `val` carry the train-chromosome regions'
    training-metacell mean and offset; chr16 has no training ATAC, so `chr16` carries neither."""
    mc, seqs = fold["metacells"], fold["sequences"]
    cell = grid_cell(fold, "val_metacells_x_train_chroms")
    stop = grid_cell(fold, "val_metacells_x_chr16")
    expr = cell_inputs(mc, "tf", mc.obs["split"].to_numpy() == "train")
    rng = np.random.default_rng(seed)

    def pick(n):
        return np.arange(n) if n_regions is None else np.sort(rng.choice(n, min(n_regions, n), replace=False))

    on, on16 = pick(cell.obs.shape[1]), pick(stop.obs.shape[1])
    train = Pairs.of(seqs[np.where(cell.regions)[0][on]], cell.obs_train[:, on], expr[cell.train_units], dev,
                     cell.obs_train[:, on])
    val = Pairs.of(seqs[:0], cell.obs[:, on], expr[cell.units], dev)
    return {
        "cell": cell,
        "stop": stop,
        "regions": on,
        "chr16_regions": on16,
        "train": train,
        "chr16": Pairs.of(seqs[np.where(stop.regions)[0][on16]], stop.obs[:, on16], expr[stop.units], dev),
        "val": Pairs(train.seqs, val.y, val.expr, train.mean, train.offset),
    }


class Stream:
    """Draws from 0..n-1 in successive random permutations, so every index is drawn once per n draws and any 2n - 1
    consecutive draws hold every index. Indices left over from one permutation that start a batch are moved to the
    end of the next permutation, so a batch never repeats an index."""

    def __init__(self, n: int, rng: np.random.Generator):
        self.n, self.rng, self.order = n, rng, np.empty(0, np.int64)

    def take(self, k: int) -> np.ndarray:
        assert k <= self.n
        out, self.order = self.order[:k], self.order[k:]
        if len(out) < k:
            perm = self.rng.permutation(self.n)
            used = np.isin(perm, out)
            perm = np.concatenate([perm[~used], perm[used]])
            need = k - len(out)
            out, self.order = np.concatenate([out, perm[:need]]), perm[need:]
        return out


def batches(n_regions: int, n_units: int, seed: int):
    """Endless (region indices, unit indices) per batch: REGIONS regions and UNITS units, each from its own Stream,
    so every unit has the same draw rate and each cell type is drawn in proportion to its metacell count."""
    rng = np.random.default_rng(seed)
    regions, units = Stream(n_regions, rng), Stream(n_units, rng)
    while True:
        yield regions.take(REGIONS), units.take(UNITS)


def forward(model, seqs, expr, offset=None):
    """Logits (units, regions) from one-hot seqs and log1p(CP10k) expr. A deviation model returns (logits, mean
    logits (regions,)), its logits adding `offset` (regions,) or, where that is None, its mean head's logits."""
    inputs = build_keys(expr) if isinstance(model, CrossAttnModel) else (expr,)
    if model.deviation:
        return model(seqs.float(), *inputs, offset=offset)
    return model(seqs.float(), *inputs)


@torch.no_grad()
def predict_logits(model, data: Pairs, amp=False) -> np.ndarray:
    """Logits (units, regions) in eval mode. All units go through each forward, so the stem runs once per region,
    with regions chunked to keep about PAIRS_PER_FORWARD pairs per forward. A deviation model adds `data.offset`, or its
    mean head's logits where that is None."""
    model.eval()
    M, R = data.y.shape
    units = min(M, PAIRS_PER_FORWARD)
    regions = max(1, PAIRS_PER_FORWARD // units)
    out = np.empty((M, R), np.float32)
    for i in range(0, R, regions):
        for j in range(0, M, units):
            with torch.autocast(data.seqs.device.type, torch.float16, enabled=amp):
                logits = forward(model, data.seqs[i : i + regions], data.expr[j : j + units],
                                 None if data.offset is None else data.offset[i : i + regions])
                if model.deviation:
                    logits = logits[0]
                out[j : j + units, i : i + regions] = logits.float().cpu().numpy()
    return out


def bce(model, data: Pairs, amp=False) -> float:
    return bce_loss(torch.from_numpy(predict_logits(model, data, amp)), data.y.cpu()).item()


def pearson(model, data: Pairs, amp=False) -> float:
    """Mean per-region Pearson across units of the predicted and observed fraction open, over regions that vary."""
    return M.score(M.sigmoid(predict_logits(model, data, amp)), data.y.cpu().numpy())["pearson_mean"]


@torch.no_grad()
def recompute_bn(model, seqs, amp=False):
    """Replace the stem BatchNorm running statistics by their average over `seqs` in batches of REGIONS, at the
    current weights."""
    bns = [m for m in model.stem.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    momentum = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.stem.train()
    for i in range(0, len(seqs), REGIONS):
        with torch.autocast(seqs.device.type, torch.float16, enabled=amp):
            model.stem(seqs[i : i + REGIONS].float())
    for m, mom in zip(bns, momentum):
        m.momentum = mom


def param_groups(model, weight_decay):
    """Weight decay on linear and conv weights only: not on norms, biases or embeddings."""
    skip = {id(p) for m in model.modules() if isinstance(m, (torch.nn.LayerNorm, torch.nn.BatchNorm1d, torch.nn.Embedding))
            for p in m.parameters(recurse=False)}
    named = list(model.named_parameters())
    decay = [p for n, p in named if id(p) not in skip and not n.endswith("bias")]
    rest = [p for n, p in named if id(p) in skip or n.endswith("bias")]
    return [{"params": decay, "weight_decay": weight_decay}, {"params": rest, "weight_decay": 0.0}]


class Trainer:
    """Trains `model` on `data` (training metacells x training regions) for at most max_pairs // PER_BATCH steps, a
    backstop: AdamW, global gradient-norm clip, fp16 autocast with a GradScaler when `amp` (default: on CUDA only). The
    LR rises linearly to `lr` over `warmup_steps`, then stays there, halving (not below MIN_LR) after every
    PLATEAU_EVALS consecutive evaluations without a new best `val` BCE; it does not depend on max_pairs.
    Every `eval_every_pairs` and after the last step it recomputes the stem BatchNorm statistics on BN_REGIONS fixed
    training regions, then records BCE on `val` (checkpoint selection) and on each of `monitor` (reported only). With a patience, it stops after that many evaluations without a new best.
    With a tripwire (threshold, n), it stops and sets `tripped` when none of the first n evaluations has `val` BCE below
    the threshold. With `max_hours`, it stops once its training loop has run that many hours in all, counted across
    resumes. With `augment`, each training batch's sequences go through XChrom's augmentation (one draw per batch from
    the global torch RNG, which checkpoints hold); evaluation and BatchNorm recomputation see unaugmented sequences.
    `stopped_by` names the rule that ended the run. With `pearson`, each evaluation also records `val_pearson`, the
    mean per-region Pearson of `val` (reported only; selection stays on BCE).
    A deviation model trains on BCE of offset + deviation against `data.y` plus BCE of its mean head's logits against
    `data.mean` (`train_bce` records the first); `data` must carry both.
    `model` ends at its last step; `best_state` is the CPU state dict with the lowest `val` BCE."""

    def __init__(self, model, data: Pairs, val: Pairs, max_pairs: int, eval_every_pairs: int, patience=None, lr=LR,
                 weight_decay=WEIGHT_DECAY, seed=0, amp=None, monitor=None, tripwire=None, warmup_steps=WARMUP_STEPS,
                 max_hours=None, augment=False, pearson=False):
        self.model, self.data, self.val, self.monitor, self.augment = model, data, val, monitor or {}, augment
        self.pearson = pearson
        assert not model.deviation or (data.mean is not None and data.offset is not None), "a deviation model trains on offsets"
        self.dev = data.seqs.device
        self.amp = self.dev.type == "cuda" if amp is None else amp
        self.steps, self.every = max_pairs // PER_BATCH, max(1, eval_every_pairs // PER_BATCH)
        self.patience, self.seed, self.tripwire, self.tripped = patience, seed, tripwire, False
        self.max_hours, self.hours = max_hours, 0.0
        self.config = {"lr": lr, "warmup_steps": warmup_steps, "seed": seed, "pairs_shape": tuple(data.y.shape)}
        model.to(self.dev)
        self.opt = torch.optim.AdamW(param_groups(model, weight_decay), lr=lr)
        self.peak, self.warmup_steps, self.scale, self.plateau = lr, warmup_steps, 1.0, 0
        self.scaler = torch.amp.GradScaler(self.dev.type, enabled=self.amp)
        n_regions = data.y.shape[1]
        bn = np.random.default_rng(BN_SEED).permutation(n_regions)[: min(BN_REGIONS, n_regions)]
        self.bn_seqs = data.seqs[torch.from_numpy(bn).to(self.dev)]
        self.draws = batches(n_regions, data.y.shape[0], seed)
        self.step, self.bad, self.best, self.best_state, self.history = 0, 0, math.inf, None, []
        self.total, self.n, self.train_seconds, self.lr_used = 0.0, 0, 0.0, None

    @property
    def stopped_by(self):
        """"tripwire", "patience", "backstop" (the pairs ceiling) or "budget" (max_hours); None while the run goes on."""
        if self.tripped:
            return "tripwire"
        if self.patience is not None and self.bad >= self.patience:
            return "patience"
        if self.step >= self.steps:
            return "backstop"
        if self.max_hours is not None and self.hours >= self.max_hours:
            return "budget"
        return None

    @property
    def done(self) -> bool:
        return self.stopped_by is not None

    def train_step(self) -> float:
        t0 = time.time()
        self.model.train()
        r, u = (torch.from_numpy(i).to(self.dev) for i in next(self.draws))
        seqs = self.data.seqs[r].float()
        if self.augment:
            seqs = xchrom_augment(seqs)
        with torch.autocast(self.dev.type, torch.float16, enabled=self.amp):
            out = forward(self.model, seqs, self.data.expr[u], None if self.data.offset is None else self.data.offset[r])
        if self.model.deviation:
            value = bce_loss(out[0], self.data.y[u[:, None], r[None]])
            total = value + bce_loss(out[1], self.data.mean[r])
        else:
            value = total = bce_loss(out, self.data.y[u[:, None], r[None]])
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(total).backward()
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), CLIP_NORM)
        self.lr_used = self.peak * min(1.0, (self.step + 1) / self.warmup_steps) * self.scale
        for g in self.opt.param_groups:
            g["lr"] = self.lr_used
        self.scaler.step(self.opt)
        self.scaler.update()
        self.step += 1
        loss = value.item()
        self.total, self.n = self.total + loss, self.n + 1
        self.train_seconds += time.time() - t0
        return loss

    def evaluate(self, log=print):
        t0 = time.time()
        recompute_bn(self.model, self.bn_seqs, self.amp)
        v = bce(self.model, self.val, self.amp)
        h = {"step": self.step, "pairs": self.step * PER_BATCH, "lr": self.lr_used, "train_bce": self.total / self.n,
             "val_bce": v, **({"val_pearson": pearson(self.model, self.val, self.amp)} if self.pearson else {}),
             **{f"{k}_bce": bce(self.model, d, self.amp) for k, d in self.monitor.items()},
             "train_seconds": self.train_seconds, "train_pairs_per_s": self.n * PER_BATCH / self.train_seconds,
             "eval_seconds": time.time() - t0}
        self.history.append(h)
        log(h)
        self.total, self.n, self.train_seconds = 0.0, 0, 0.0
        if v < self.best:
            self.best, self.bad, self.plateau = v, 0, 0
            self.best_state = {k: t.detach().cpu().clone() for k, t in self.model.state_dict().items()}
        else:
            self.bad, self.plateau = self.bad + 1, self.plateau + 1
            if self.plateau == PLATEAU_EVALS:
                self.scale, self.plateau = max(self.scale / 2, MIN_LR / self.peak), 0
        if self.tripwire is not None and len(self.history) == self.tripwire[1]:
            self.tripped = self.best >= self.tripwire[0]

    def run(self, log=print, checkpoints=None, every_seconds=EVERY_SECONDS):
        saved = clock = time.monotonic()
        while not self.done:
            self.train_step()
            evaluated = self.step % self.every == 0 or self.step == self.steps
            if evaluated:
                self.evaluate(log)
            now = time.monotonic()
            self.hours, clock = self.hours + (now - clock) / 3600, now
            if checkpoints is not None and (evaluated or self.done or now - saved >= every_seconds):
                checkpoints.save(self.state_dict())
                saved = time.monotonic()
        assert self.best_state is not None or self.stopped_by == "budget", "no finite validation BCE"
        return self

    def state_dict(self) -> dict:
        """A detached snapshot of everything a resumed run needs, global RNG states included; the sampler is restored
        by replaying `step` batches from the seed, and pairs seen are step x PER_BATCH."""
        return copy.deepcopy({"config": self.config, "rng": rng_state(), "model": self.model.state_dict(), "opt": self.opt.state_dict(), "scale": self.scale, "plateau": self.plateau,
                "scaler": self.scaler.state_dict(), "step": self.step, "bad": self.bad, "best": self.best,
                "best_state": self.best_state, "history": self.history, "total": self.total, "n": self.n, "tripped": self.tripped,
                "train_seconds": self.train_seconds, "lr_used": self.lr_used, "hours": self.hours})

    def load_state_dict(self, state: dict):
        assert state["config"] == self.config, f"checkpoint {state['config']} does not match this run's {self.config}"
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["opt"])
        self.scaler.load_state_dict(state["scaler"])
        for k in ("step", "bad", "best", "best_state", "history", "total", "n", "train_seconds", "lr_used", "tripped", "scale", "plateau", "hours"):
            setattr(self, k, state[k])
        self.draws = batches(self.data.y.shape[1], self.data.y.shape[0], self.seed)
        for _ in range(self.step):
            next(self.draws)
        set_rng_state(state["rng"])
