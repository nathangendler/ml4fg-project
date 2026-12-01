"""Frozen cross-attention inference for expression deletions and baseline attention."""
import math
import time

import numpy as np
import torch

from ml4fg import final_eval as F, final_inference as FI
from ml4fg.model import CrossAttnModel, N_TOKENS, build_keys
from . import core

ATTENTION_PARITY_ATOL = 1e-4


def _indices(values, size, label, *, empty=False):
    values = np.asarray(values)
    if values.ndim != 1 or (not empty and not len(values)):
        raise ValueError(f"{label} must be a nonempty one-dimensional index list")
    if not len(values) and empty:
        return np.empty(0, dtype=np.int64)
    if (values.dtype.kind not in "iu" or (values < 0).any() or (values >= size).any()
            or len(np.unique(values)) != len(values)):
        raise ValueError(f"{label} must contain unique, in-range integer indices")
    return values.astype(np.int64, copy=False)


def _cached_forward(model, tokens, expression, attention_columns=None):
    """Run the original blocks/head on cached stem tokens, reducing each layer immediately."""
    key_idx, key_bias = build_keys(expression)
    x = tokens[None].expand(len(expression), -1, -1, -1)
    masks = None if attention_columns is None else [
        torch.isin(key_idx, torch.as_tensor(columns, device=key_idx.device))
        for columns in attention_columns]
    attention = None if masks is None else tokens.new_zeros(
        len(masks), len(expression), tokens.shape[0], tokens.shape[1])
    for block in model.blocks:
        weights = None if masks is None else []
        x = block(x, model.cos, model.sin, tf_table=model.tf_emb.weight,
                  key_idx=key_idx, mask=key_bias[:, None, None, :], weights=weights)
        if masks is not None:
            w = weights[0]
            for index, mask in enumerate(masks):
                attention[index] += torch.einsum("mhrlk,mk->mrl", w, mask.to(w.dtype)) / w.shape[1]
    logits = model.head(model.norm(x).mean(2)).squeeze(-1)
    if attention is not None:
        attention /= len(model.blocks)
    return logits, attention


def _conditions(expression, interventions, controls, unit_ids):
    """Map every available intervention/unit pair to its destination without changing inputs."""
    n_units, n_tf = expression.shape
    if not interventions or len(controls) != len(interventions):
        raise ValueError("Each intervention requires one ordered random-control record")
    ids = [item["id"] for item in interventions]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Intervention IDs must be nonempty and unique")
    columns = [_indices(item["indices"], n_tf, "TF columns", empty=True) for item in interventions]
    n_controls = controls[0]["n_controls"]
    if type(n_controls) is not int or n_controls < 0:
        raise ValueError("n_controls must be a nonnegative integer")
    available = np.zeros((len(interventions), n_controls, n_units), dtype=bool)
    no_op = np.zeros((len(interventions), n_units), dtype=bool)
    rows, destinations, unchanged = [], [], []

    def add(destination, original, changed):
        if np.array_equal(original, changed):
            unchanged.append(destination)
        else:
            rows.append(changed)
            destinations.append(destination)

    for index, (target, record) in enumerate(zip(columns, controls)):
        if (record["unit_ids"] != unit_ids or record["n_controls"] != n_controls
                or len(record["columns"]) != n_units or len(record["status"]) != n_units):
            raise ValueError("Random controls differ in unit order or dimensions")
        modified = core.zero_columns(expression, target.tolist())
        for unit in range(n_units):
            no_op[index, unit] = np.array_equal(expression[unit], modified[unit])
            add((index, None, unit), expression[unit], modified[unit])
            if len(record["columns"][unit]) != n_controls:
                raise ValueError("Random controls differ in replicate count")
            status = record["status"][unit]
            if status not in {"ok", "no_op", "insufficient_controls"}:
                raise ValueError("Unknown random-control status")
            for control, values in enumerate(record["columns"][unit]):
                if values is None:
                    if status != "insufficient_controls":
                        raise ValueError("Missing random control is not marked unavailable")
                    continue
                if status == "insufficient_controls":
                    raise ValueError("Unavailable random controls cannot supply TF columns")
                selected = _indices(values, n_tf, "Random-control TF columns", empty=True)
                changed = core.zero_columns(expression[unit:unit + 1], selected.tolist())[0]
                if status == "no_op" and not np.array_equal(expression[unit], changed):
                    raise ValueError("A declared no-op control changes expression")
                available[index, control, unit] = True
                add((index, control, unit), expression[unit], changed)
    changed = np.stack(rows) if rows else np.empty((0, n_tf), dtype=expression.dtype)
    return columns, changed, destinations, unchanged, available, no_op


def infer_interventions(fold, run, units, cols, interventions, controls, device="cpu",
                        region_batch=8, condition_batch=8, progress=None):
    """Return FP32 logits and baseline attention; never read ATAC targets or write files.

    ``interventions`` is an ordered list of ``{id, indices}`` TF-column records.
    ``controls[i]`` is core.random_controls' record, with columns[unit][control].
    Outputs are baseline_logits[M,R], intervention_logits[I,M,R],
    control_logits[I,C,M,R], baseline_attention[I,M,R,28]. Unavailable controls
    remain NaN and are identified by control_available[I,C,M]. No-op conditions
    copy baseline logits exactly. condition_batch bounds unit-condition rows.
    ``progress``, when supplied, receives a dict after each region batch.
    """
    if run.get("model") != "main_reg":
        raise ValueError("Interpretation requires the frozen main_reg cross-attention model")
    for value in (region_batch, condition_batch):
        if type(value) is not int or value < 1:
            raise ValueError("Inference batch sizes must be positive integers")
    units = _indices(units, len(fold["metacells"].obs), "Units")
    cols = _indices(cols, len(fold["regions"]), "Regions")
    started = time.monotonic()
    local_run = run | {"checkpoint_path": str(F.resolve(run["checkpoint_path"]))}
    _, model, sequences, expression, dev, info = FI._prepare_inference(fold, local_run, units, cols, device)
    if not isinstance(model, CrossAttnModel) or not len(model.blocks):
        raise ValueError("Frozen checkpoint did not produce a cross-attention model")
    if "selected" in run and not math.isclose(run["selected"]["val_bce"], info["best"], rel_tol=0, abs_tol=1e-9):
        raise ValueError("Frozen selected BCE disagrees with the checkpoint")
    if (expression < 0).any():
        raise ValueError("TF log-expression must be nonnegative")
    unit_ids = fold["metacells"].obs.index[units].astype(str).tolist()
    target_columns, changed, destinations, unchanged, available, no_op = _conditions(
        expression, interventions, controls, unit_ids)
    n_interventions, n_controls, n_units = available.shape
    n_regions = len(cols)
    baseline = np.empty((n_units, n_regions), dtype=np.float32)
    perturbed = np.empty((n_interventions, n_units, n_regions), dtype=np.float32)
    random = np.full((n_interventions, n_controls, n_units, n_regions), np.nan, dtype=np.float32)
    attention = np.empty((n_interventions, n_units, n_regions, N_TOKENS), dtype=np.float32)
    parity_max, stem_batches = 0.0, 0
    model.eval()
    with torch.inference_mode(), torch.autocast(device_type=dev.type, enabled=False):
        for first in range(0, n_regions, region_batch):
            last = min(first + region_batch, n_regions)
            tokens = model.stem(torch.as_tensor(sequences[first:last], device=dev).float())
            stem_batches += 1
            if tokens.shape[1] != N_TOKENS:
                raise ValueError("Frozen model token count differs from the attention contract")
            for unit_start in range(0, n_units, condition_batch):
                unit_stop = min(unit_start + condition_batch, n_units)
                expr = torch.as_tensor(expression[unit_start:unit_stop], device=dev)
                logits, _ = _cached_forward(model, tokens, expr)
                explicit, weights = _cached_forward(model, tokens, expr, target_columns)
                difference = float((logits - explicit).abs().max())
                if not math.isfinite(difference) or difference > ATTENTION_PARITY_ATOL:
                    raise ValueError("Explicit attention logits exceed the fixed FP32 parity tolerance")
                parity_max = max(parity_max, difference)
                baseline[unit_start:unit_stop, first:last] = logits.cpu().numpy()
                attention[:, unit_start:unit_stop, first:last] = weights.cpu().numpy()
            for condition_start in range(0, len(changed), condition_batch):
                condition_stop = min(condition_start + condition_batch, len(changed))
                expr = torch.as_tensor(changed[condition_start:condition_stop], device=dev)
                logits, _ = _cached_forward(model, tokens, expr)
                values = logits.cpu().numpy()
                for offset, (index, control, unit) in enumerate(destinations[condition_start:condition_stop]):
                    destination = perturbed[index, unit] if control is None else random[index, control, unit]
                    destination[first:last] = values[offset]
            for index, control, unit in unchanged:
                destination = perturbed[index, unit] if control is None else random[index, control, unit]
                destination[first:last] = baseline[unit, first:last]
            if progress is not None:
                progress({"completed_regions": last, "total_regions": n_regions,
                          "elapsed_seconds": time.monotonic() - started})
    if (not all(np.isfinite(value).all() for value in (baseline, perturbed, attention))
            or not np.isfinite(random[available]).all() or not np.isnan(random[~available]).all()):
        raise ValueError("Nonfinite interpretation output outside declared unavailable controls")
    return {"baseline_logits": baseline, "intervention_logits": perturbed, "control_logits": random,
            "baseline_attention": attention, "control_available": available, "intervention_no_op": no_op,
            "runtime": {"device": str(dev), "torch": torch.__version__, "elapsed_seconds": time.monotonic() - started,
                        "inference_precision": "float32, no autocast", "region_batch": region_batch,
                        "condition_batch": condition_batch, "stem_batches": stem_batches,
                        "changed_unit_conditions": len(changed), "reused_no_op_conditions": len(unchanged),
                        "explicit_attention_logit_max_abs_difference": parity_max,
                        "explicit_attention_logit_tolerance": ATTENTION_PARITY_ATOL,
                        "explicit_attention_logit_parity_status": "pass",
                        "attention_reduction": "sum intervention TF keys; uniform mean over heads and layers"}}
