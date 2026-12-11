"""Read-only prediction from an explicitly hashed, validation-selected checkpoint."""
import hashlib
import math
from collections.abc import Mapping

import numpy as np
import torch

from ml4fg import train as T
from ml4fg import train_xchrom as tx
from ml4fg.folds import fraction_open
from ml4fg.model import AdaLNModel, CrossAttnModel, SEQ_LEN, region_offsets
from ml4fg.xchrom import DROPOUT, XChrom

TRANSFORMERS = {"main": CrossAttnModel, "main_reg": CrossAttnModel,
                "adaln": AdaLNModel, "adaln_reg": AdaLNModel}
XCHROM_INPUT = {"xchrom": "rna", "xchrom_tf": "tf"}
OFFSETS = {"test_metacells_x_train_chroms": "observed training-metacell offset",
           "test_metacells_x_chr8_chr9": "sequence-only mean head"}


def deviation(run):
    return bool((run.get("variant") or {}).get("deviation", False))


def offset_sources(run):
    """Which offset each final grid's predictions add, for a deviation run; None for a plain run."""
    return dict(OFFSETS) if deviation(run) else None


def training_offsets(fold, cols):
    """The observed offsets of region columns `cols`, from the fold's training metacells only."""
    mc = fold["metacells"]
    train = np.flatnonzero((mc.obs["split"] == "train").to_numpy())
    return region_offsets(fraction_open(mc).tocsr()[train][:, cols].toarray())[1]


def _selected_loop(state, model):
    if model not in TRANSFORMERS and model not in XCHROM_INPUT:
        raise ValueError(f"unknown model {model!r}; use canonical model names and a separate seed")
    if not isinstance(state, Mapping):
        raise ValueError("checkpoint must be a state dictionary")
    loop = state if model in TRANSFORMERS else state.get("loop")
    if not isinstance(loop, Mapping):
        raise ValueError(f"{model}: missing checkpoint loop")
    return loop


def selected_weights(state, model):
    """Return only the validation-selected weights; never fall back to current weights."""
    weights = _selected_loop(state, model).get("best_state")
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError(f"{model}: missing validation-selected best_state")
    if not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in weights.items()):
        raise ValueError(f"{model}: best_state must map parameter names to tensors")
    return weights


def selected_checkpoint_info(state, model):
    """Selection provenance for comparison with the frozen report, without using current weights."""
    selected_weights(state, model)
    loop = _selected_loop(state, model)
    best, history, config = loop.get("best"), loop.get("history"), state.get("config")
    if not isinstance(best, (int, float)) or not math.isfinite(best):
        raise ValueError(f"{model}: missing finite validation-selection BCE")
    if not isinstance(history, list) or not history or not isinstance(config, Mapping):
        raise ValueError(f"{model}: missing selection history or checkpoint config")
    progress_key = "step" if model in TRANSFORMERS else "epoch"
    for entry in history:
        if not isinstance(entry, Mapping) or progress_key not in entry or "val_bce" not in entry:
            raise ValueError(f"{model}: malformed validation-selection history")
        if not isinstance(entry["val_bce"], (int, float)) or not math.isfinite(entry["val_bce"]):
            raise ValueError(f"{model}: nonfinite validation-selection history")
    if not math.isclose(best, min(h["val_bce"] for h in history), rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError(f"{model}: best BCE disagrees with validation-selection history")
    return {"best": best, "history": history, "config": config, "progress_key": progress_key}


def load_checkpoint(run):
    """Hash and load the exact requested local checkpoint, never searching for a newer file."""
    expected = run.get("checkpoint_sha256")
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("checkpoint_sha256 must be a lowercase SHA-256 hex digest")
    if not run.get("checkpoint_path"):
        raise ValueError("checkpoint_path is required")
    with open(run["checkpoint_path"], "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"checkpoint SHA-256 mismatch: {run['checkpoint_path']}")
        f.seek(0)
        return torch.load(f, map_location="cpu", weights_only=False)


def _prepare_inference(fold, run, units, cols, device):
    name = run["model"]
    state = load_checkpoint(run)
    info = selected_checkpoint_info(state, name)
    weights = selected_weights(state, name)
    config = run.get("config", {})
    if not isinstance(config, Mapping) or config.get("model", name) != name:
        raise ValueError("run config disagrees with model")
    mc, regions = fold["metacells"], fold["regions"]
    train = (mc.obs["split"] == "train").to_numpy()
    if not len(units) or not len(cols):
        raise ValueError("inference requires nonempty metacell and region selections")
    seqs = np.asarray(fold["sequences"])
    if seqs.shape != (len(regions), SEQ_LEN, 4) or seqs.dtype != np.uint8:
        raise ValueError("sequences must be region-aligned uint8 one-hot (regions, 1344, 4)")
    seqs = seqs[cols]
    kind = XCHROM_INPUT.get(name, "tf")
    if kind == "rna" and not train.any():
        raise ValueError("RNA normalization requires training metacells")
    cells = tx.cell_inputs(mc, kind, train)[units]
    if not np.isfinite(cells).all():
        raise ValueError("nonfinite cell inputs")
    dev = torch.device(device)
    if name in TRANSFORMERS:
        dropout = DROPOUT if name.endswith("_reg") else 0.0
        if config.get("dropout", dropout) != dropout or config.get("augment", name.endswith("_reg")) != name.endswith("_reg"):
            raise ValueError("run regularization config disagrees with model family")
        n_tf = len(mc.uns["tfs"])
        if cells.shape[1] != n_tf:
            raise ValueError("TF inputs disagree with the fold's ordered TF list")
        model = TRANSFORMERS[name](n_tf, dropout=dropout, **({"deviation": True} if deviation(run) else {}))
    else:
        if config.get("cell_input", kind) != kind:
            raise ValueError("run cell_input config disagrees with XChrom model family")
        model = XChrom(cells.shape[1], deviation=deviation(run))
    model.load_state_dict(weights, strict=True)
    model.to(dev).eval()
    return name, model, seqs, cells, dev, info


def _predict(name, model, seqs, cells, dev, amp=False, offset=None):
    """A deviation model adds `offset` (regions,), or its mean head's logits where that is None."""
    with torch.inference_mode():
        if name in TRANSFORMERS:
            # Pairs.y is used only for its shape by the existing prediction delegate.
            data = T.Pairs(torch.as_tensor(seqs, device=dev),
                           torch.empty((len(cells), len(seqs)), device=dev),
                           torch.as_tensor(cells, device=dev),
                           offset=None if offset is None else torch.as_tensor(offset, device=dev))
            logits = T.predict_logits(model, data, amp=amp)
        else:
            logits = tx.predict_logits(model, seqs, cells, dev, offset=offset)
    logits = np.asarray(logits, dtype=np.float32)
    if logits.shape != (len(cells), len(seqs)) or not np.isfinite(logits).all():
        raise ValueError("inference did not produce finite, aligned logits")
    return logits


def infer_run(fold, run: dict, device="cpu") -> np.ndarray:
    """Float32 logits: test-split metacells x train/test regions, both in source order.

    ``run`` requires canonical ``model``, ``checkpoint_path`` and ``checkpoint_sha256``.
    Optional ``config`` is the frozen training-report config; any model, dropout,
    augmentation or XChrom input fields must agree with the selected model family.
    Optional ``variant`` with ``deviation`` builds the deviation model: training-chromosome columns add their
    observed offsets, from training-metacell ATAC only, and chr8/chr9 columns its mean head (``OFFSETS``).
    No test or validation ATAC is read. Stored BatchNorm buffers are used without recalibration.
    """
    units = np.flatnonzero((fold["metacells"].obs["split"] == "test").to_numpy())
    cols = np.flatnonzero(fold["regions"]["split"].isin(["train", "test"]).to_numpy())
    name, model, seqs, cells, dev, _ = _prepare_inference(fold, run, units, cols, device)
    if not deviation(run):
        return _predict(name, model, seqs, cells, dev)
    seen = (fold["regions"]["split"].to_numpy()[cols] == "train")
    logits = np.empty((len(units), len(cols)), np.float32)
    logits[:, seen] = _predict(name, model, seqs[seen], cells, dev, offset=training_offsets(fold, cols[seen]))
    logits[:, ~seen] = _predict(name, model, seqs[~seen], cells, dev)
    return logits


def validation_replay(fold, run: dict, device="cpu", tolerance=0.001, columns=None) -> dict:
    """Replay selection BCE on validation metacells x chr16, or x training-chromosome region `columns` (the v2
    selection grid, where a deviation model adds the observed offsets), before test inference.

    The historical precision is the gate; FP32 BCE is additionally recorded because
    final predictions use FP32. Validation ATAC enters only the loss; a deviation model's offsets
    come from training-metacell ATAC. No BatchNorm statistics are updated and no checkpoint is chosen or modified.
    """
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("validation replay tolerance must be finite and nonnegative")
    mc, regions = fold["metacells"], fold["regions"]
    units = np.flatnonzero((mc.obs["split"] == "val").to_numpy())
    offset = None
    if columns is None:
        cols = np.flatnonzero((regions["chrom"] == "chr16").to_numpy())
        if np.any(regions.iloc[cols]["split"].to_numpy() != "val"):
            raise ValueError("chr16 must be the validation chromosome")
    else:
        cols = np.asarray(columns)
        if np.any(regions.iloc[cols]["split"].to_numpy() != "train"):
            raise ValueError("selection columns must be training-chromosome regions")
        offset = training_offsets(fold, cols) if deviation(run) else None
    name, model, seqs, cells, dev, info = _prepare_inference(fold, run, units, cols, device)
    expected = info["best"]
    if "selected" in run and not math.isclose(run["selected"]["val_bce"], expected, rel_tol=0, abs_tol=1e-9):
        raise ValueError("frozen selection BCE disagrees with checkpoint")
    counts = mc.X[units][:, cols]
    counts = counts.toarray() if hasattr(counts, "toarray") else np.asarray(counts)
    n_cells = mc.obs.iloc[units]["n_cells"].to_numpy()
    if np.any(n_cells <= 0):
        raise ValueError("validation metacells must contain member cells")
    targets = np.asarray(counts / n_cells[:, None], np.float32)
    if not np.isfinite(targets).all() or np.any((targets < 0) | (targets > 1)):
        raise ValueError("validation fractions must be finite and within [0, 1]")
    amp = bool(run.get("config", {}).get("amp", False)) if name in TRANSFORMERS else False
    historical = _predict(name, model, seqs, cells, dev, amp=amp, offset=offset)
    historical_bce = float(torch.nn.functional.binary_cross_entropy_with_logits(
        torch.from_numpy(historical), torch.from_numpy(targets)))
    fp32 = _predict(name, model, seqs, cells, dev, offset=offset) if amp else historical
    fp32_bce = float(torch.nn.functional.binary_cross_entropy_with_logits(
        torch.from_numpy(fp32), torch.from_numpy(targets)))
    grid = "val_metacells_x_chr16" if columns is None else "val_metacells_x_selection"
    audit = {"grid": grid, "n_units": len(units), "n_regions": len(cols),
             "reported_bce": expected, "historical_amp": amp, "device": str(dev),
             "historical_precision_bce": historical_bce, "float32_bce": fp32_bce,
             "historical_absolute_difference": abs(historical_bce - expected),
             "float32_absolute_difference": abs(fp32_bce - expected), "tolerance": tolerance,
             "status": "pass" if abs(historical_bce - expected) <= tolerance else "fail"}
    return audit
