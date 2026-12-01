"""Paired TF interventions and conditional, whole-region uncertainty estimates.

These statistics describe a fixed model and fixed random-control sets. They do
not estimate training-seed variability or establish biological causality.
"""

import hashlib
import json

import numpy as np
import torch
from scipy.special import expit
from scipy.stats import rankdata


def _columns(columns, n_tf):
    values = list(columns)
    if any(not isinstance(i, (int, np.integer)) or isinstance(i, bool) for i in values):
        raise ValueError("TF columns must be integers")
    if any(i < 0 or i >= n_tf for i in values):
        raise ValueError("TF column outside the expression matrix")
    return sorted(set(int(i) for i in values))


def _expression(expression):
    values = expression.detach().cpu().numpy() if isinstance(expression, torch.Tensor) else np.asarray(expression)
    if values.ndim != 2 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expression must be a finite, nonnegative metacell-by-TF matrix")
    return values


def zero_columns(expression, columns):
    """Clone dense expression and remove only the specified TF columns."""
    if isinstance(expression, torch.Tensor):
        if expression.ndim != 2 or not torch.isfinite(expression).all() or (expression < 0).any():
            raise ValueError("Expression must be a finite, nonnegative metacell-by-TF matrix")
        out = expression.clone()
    else:
        _expression(expression)
        out = np.array(expression, copy=True)
    out[:, _columns(columns, out.shape[1])] = 0
    return out


def intervention_eligibility(tf_names, focal, group_members, *, untrained_tfs, train_expression=None):
    """Use the fold's cell-level support exclusions, never metacell detection.

    An unavailable focal TF invalidates both its singleton and anchored group.
    Optional train_expression only checks the recorded TF axis and input values.
    """
    names = list(tf_names)
    members = sorted(set(group_members))
    if len(names) != len(set(names)) or not names or focal not in members:
        raise ValueError("TF names must be unique and the anchored group must include its focal TF")
    if train_expression is not None and _expression(train_expression).shape[1] != len(names):
        raise ValueError("Training expression has the wrong TF axis")
    untrained = set(untrained_tfs)
    indices = {name: i for i, name in enumerate(names)}
    included = [name for name in members if name in indices and name not in untrained]
    missing = [name for name in members if name not in indices]
    excluded = [name for name in members if name in indices and name in untrained]
    reason = "focal_missing" if focal not in indices else "focal_untrained" if focal in untrained else None
    return {
        "status": "unavailable" if reason else "ok",
        "reason": reason,
        "focal": focal,
        "singleton": {"indices": [] if reason else [indices[focal]], "included": [] if reason else [focal],
                      "missing": [focal] if focal not in indices else [],
                      "untrained": [focal] if focal in indices and focal in untrained else []},
        "group": {"indices": [] if reason else [indices[name] for name in included],
                  "included": included, "missing": missing, "untrained": excluded,
                  "exclude_indices": [indices[name] for name in members if name in indices]},
        "trained_mask": [name not in untrained for name in names],
    }


def random_controls(expression, target_columns, trained_mask, *, unit_ids, exclude_columns=None,
                    n_controls=32, seed=0):
    """Draw cardinality-matched expressed TF removals, stable across unit chunks.

    Every set is sampled without replacement; different controls can reuse TFs.
    All target-group columns must be supplied in exclude_columns for a singleton
    anchored to a larger group. An unavailable control has columns/mass=None.
    """
    expr = _expression(expression)
    n_units, n_tf = expr.shape
    target = _columns(target_columns, n_tf)
    excluded = set(target) | set(_columns([] if exclude_columns is None else exclude_columns, n_tf))
    trained = np.asarray(trained_mask, dtype=bool)
    ids = [str(value) for value in unit_ids]
    if trained.shape != (n_tf,) or len(ids) != n_units or len(ids) != len(set(ids)):
        raise ValueError("Trained mask and unique unit IDs must match expression axes")
    if not all(trained[target]) or n_controls < 1 or not isinstance(n_controls, int):
        raise ValueError("Targets must be fold-trained and n_controls must be positive")
    result = {"unit_ids": ids, "n_controls": n_controls, "seed": seed,
              "columns": [], "status": [], "removed_count": [], "target_expression_mass": [],
              "random_expression_mass": [], "candidate_count": []}
    outside = np.array([i not in excluded for i in range(n_tf)])
    for unit_id, values in zip(ids, expr):
        count = int(np.count_nonzero(values[target] > 0))
        candidates = np.flatnonzero(trained & outside & (values > 0))
        key = json.dumps([int(seed), unit_id], separators=(",", ":")).encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:16], "little"))
        status = "no_op" if count == 0 else "insufficient_controls" if len(candidates) < count else "ok"
        draws = ([None] * n_controls if status == "insufficient_controls" else
                 [sorted(rng.choice(candidates, count, replace=False).tolist()) for _ in range(n_controls)])
        result["columns"].append(draws)
        result["status"].append(status)
        result["removed_count"].append(count)
        result["target_expression_mass"].append(float(values[target].sum()))
        result["random_expression_mass"].append([None if draw is None else float(values[draw].sum()) for draw in draws])
        result["candidate_count"].append(len(candidates))
    return result


def match_occurrences(labels, gc, *, clipped_lengths=None, edge_class=None, seed=0):
    """Match positives to negatives within GC/geometry strata, without replacement.

    Indices identify sampled occurrences: duplicate original regions remain
    distinct bootstrap occurrences. GC bins are [0,.05),...,[.95,1], with exact
    decimal boundaries assigned to the upper bin. Unknown-only GC is excluded.
    """
    labels = np.asarray(labels)
    gc = np.asarray(gc, dtype=float)
    if labels.ndim != 1 or gc.shape != labels.shape or not np.isin(labels, [False, True]).all():
        raise ValueError("Matching needs aligned one-dimensional binary labels and GC")
    labels = labels.astype(bool)
    if (np.isfinite(gc) & ((gc < 0) | (gc > 1))).any() or np.isinf(gc).any():
        raise ValueError("GC must be in [0,1] or NaN for unknown sequence")
    valid = np.isfinite(gc)
    bins = np.full(len(gc), -1, dtype=int)
    bins[valid] = np.minimum(np.floor(gc[valid] * 20 + 1e-12).astype(int), 19)
    strata = [bins]
    if (clipped_lengths is None) != (edge_class is None):
        raise ValueError("Token matching requires both clipped lengths and edge classes")
    if clipped_lengths is not None:
        lengths, edges = np.asarray(clipped_lengths), np.asarray(edge_class)
        if (lengths.shape != labels.shape or edges.shape != labels.shape or
                not np.isfinite(lengths).all() or (lengths <= 0).any() or
                not np.isfinite(edges).all()):
            raise ValueError("Token geometry must align with every occurrence")
        strata += [lengths, edges]
    keys = list(zip(*[part.tolist() for part in strata]))
    groups = {}
    for i, key in enumerate(keys):
        if valid[i]:
            groups.setdefault(key, [[], []])[0 if labels[i] else 1].append(i)
    rng = np.random.default_rng(seed)
    pos, neg = [], []
    for key in sorted(groups):
        positive, negative = groups[key]
        count = min(len(positive), len(negative))
        pos.extend(rng.permutation(positive)[:count].tolist())
        neg.extend(rng.permutation(negative)[:count].tolist())
    return {
        "positive_indices": pos, "negative_indices": neg, "n_pairs": len(pos),
        "n_positive": int(labels.sum()), "n_negative": int((~labels).sum()),
        "n_unmatched_positive": int(labels.sum()) - len(pos),
        "n_invalid_gc": int((~valid).sum()),
        "n_invalid_gc_positive": int((labels & ~valid).sum()),
    }


def _groups(cell_types, n_units):
    labels = np.asarray(cell_types, dtype=str)
    if labels.shape != (n_units,):
        raise ValueError("Cell types must align with metacells")
    return [(name, np.flatnonzero(labels == name)) for name in dict.fromkeys(labels.tolist())]


def _bootstrap_record(samples, n_requested, seed):
    valid = np.isfinite(samples).all(axis=1)
    return {
        "n_requested": n_requested, "n_valid": int(valid.sum()), "seed": seed,
        "status": "ok" if valid.all() else "unavailable_undefined_resamples",
        "interval_policy": "95% percentile; unavailable if any replicate is undefined",
        "resampling": "metacells within cell type and whole regions, paired across all interventions and controls",
        "matching": "repeated without replacement at sampled-occurrence level",
        "conditional_on": "selected checkpoint, observed units/regions, fixed random controls; excludes training variability",
    }


_COMPONENTS = ("raw_drop", "motif_positive_drop", "matched_negative_drop", "motif_contrast",
               "random_raw_drop", "random_motif_positive_drop", "random_matched_negative_drop",
               "random_contrast", "adjusted_contrast")


def _effect_components(drop, random_drop, matched):
    pos, neg = matched["positive_indices"], matched["negative_indices"]
    if not pos:
        return np.full(len(_COMPONENTS), np.nan)
    positive, negative = drop[pos].mean(), drop[neg].mean()
    random_positive, random_negative = random_drop[pos].mean(), random_drop[neg].mean()
    contrast, random_contrast = positive - negative, random_positive - random_negative
    return np.array([drop.mean(), positive, negative, contrast, random_drop.mean(), random_positive,
                     random_negative, random_contrast, contrast - random_contrast])


def controlled_effects(base_logits, knockout_logits, control_logits, region_has_motif, region_gc,
                       cell_types, *, control_status=None, n_bootstrap=1000, seed=0):
    """Equal-metacell probability-drop contrasts with a paired matched null.

    Arrays are [M,R], [M,R], [C,M,R]. Units with unavailable controls are
    explicitly excluded from all comparable components. No-op units are retained.
    """
    base, knockout, controls = (np.asarray(value, dtype=float) for value in
                                (base_logits, knockout_logits, control_logits))
    if (base.ndim != 2 or knockout.shape != base.shape or controls.ndim != 3 or
            controls.shape[1:] != base.shape or controls.shape[0] == 0 or min(base.shape) == 0 or
            not np.isfinite(base).all() or not np.isfinite(knockout).all()):
        raise ValueError("Logits must have aligned, finite base/knockout and [C,M,R] control axes")
    if not isinstance(n_bootstrap, int) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    n_units, n_regions = base.shape
    labels, gc = np.asarray(region_has_motif), np.asarray(region_gc, dtype=float)
    if labels.shape != (n_regions,) or gc.shape != (n_regions,):
        raise ValueError("Region annotations do not match logits")
    matched = match_occurrences(labels, gc, seed=seed)
    statuses = np.asarray(control_status if control_status is not None else ["ok"] * n_units)
    if statuses.shape != (n_units,) or not np.isin(statuses, ["ok", "no_op", "insufficient_controls"]).all():
        raise ValueError("Unknown or misaligned control status")
    available = statuses != "insufficient_controls"
    if not np.isfinite(controls[:, available]).all():
        raise ValueError("Available controls must have finite logits")
    drop = expit(base) - expit(knockout)
    # Averaging fixed controls commutes with every paired unit/region resample.
    random_drop = expit(base) - expit(controls).mean(axis=0)
    results = []
    for cell_type, all_units in _groups(cell_types, n_units):
        units = all_units[available[all_units]]
        row = {"cell_type": cell_type, "n_metacells_total": len(all_units), "n_metacells": len(units),
               "n_no_op": int(np.count_nonzero(statuses[all_units] == "no_op")),
               "n_insufficient_controls": int(np.count_nonzero(~available[all_units])),
               "n_regions": n_regions, "n_controls": controls.shape[0], "matching": matched,
               "estimate": None, "ci_low": None, "ci_high": None,
               "components": dict.fromkeys(_COMPONENTS), "confidence_intervals": dict.fromkeys(_COMPONENTS),
               "per_metacell": []}
        if not len(units) or not matched["n_pairs"]:
            if len(units):
                row["components"].update(raw_drop=float(drop[units].mean()),
                                         random_raw_drop=float(random_drop[units].mean()))
            row.update(status="unavailable", reason="no_available_controls" if not len(units) else "no_matched_regions",
                       bootstrap={"n_requested": n_bootstrap, "n_valid": 0, "seed": seed, "status": "unavailable"})
            results.append(row)
            continue
        point = _effect_components(drop[units].mean(axis=0), random_drop[units].mean(axis=0), matched)
        row.update(status="ok", reason=None, estimate=float(point[-1]),
                   components=dict(zip(_COMPONENTS, point.tolist())))
        row["per_metacell"] = [{"unit_index": int(unit), "status": str(statuses[unit]),
                               "components": dict(zip(_COMPONENTS, _effect_components(drop[unit], random_drop[unit], matched).tolist()))}
                              for unit in units]
        rng = np.random.default_rng(seed)
        samples = np.full((n_bootstrap, len(_COMPONENTS)), np.nan)
        for b in range(n_bootstrap):
            sampled_units = rng.choice(units, len(units), replace=True)
            regions = rng.integers(0, n_regions, n_regions)
            rematched = match_occurrences(labels[regions], gc[regions], seed=seed)
            samples[b] = _effect_components(drop[sampled_units].mean(axis=0)[regions],
                                           random_drop[sampled_units].mean(axis=0)[regions], rematched)
        row["bootstrap"] = _bootstrap_record(samples, n_bootstrap, seed)
        if row["bootstrap"]["status"] == "ok":
            intervals = np.quantile(samples, [0.025, 0.975], axis=0).T.tolist()
            row["confidence_intervals"] = dict(zip(_COMPONENTS, intervals))
            row["ci_low"], row["ci_high"] = intervals[-1]
        results.append(row)
    return results


def _auroc(scores, matched):
    pos, neg = matched["positive_indices"], matched["negative_indices"]
    n = len(pos)
    if not n:
        return np.nan
    ranks = rankdata(np.concatenate([scores[pos], scores[neg]]), method="average")
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * n))


def attention_association(scores, token_has_motif, token_gc, clipped_lengths, edge_class, cell_types,
                          *, n_bootstrap=1000, seed=0):
    """Attention AUROC after GC/edge/length matching, bootstrapping whole regions.

    Scores [M,R,L] have already been summed over the included TF group and
    uniformly averaged over heads/layers. Metacells are equally weighted here.
    """
    scores = np.asarray(scores, dtype=float)
    labels, gc = np.asarray(token_has_motif), np.asarray(token_gc, dtype=float)
    if (scores.ndim != 3 or min(scores.shape) == 0 or labels.shape != scores.shape[1:] or
            gc.shape != labels.shape or not np.isfinite(scores).all() or (scores < 0).any()):
        raise ValueError("Attention [M,R,L] and motif/GC [R,L] must align and scores must be finite/nonnegative")
    if not isinstance(n_bootstrap, int) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    n_units, n_regions, _ = scores.shape
    try:
        lengths = np.broadcast_to(clipped_lengths, labels.shape)
        edges = np.broadcast_to(edge_class, labels.shape)
    except ValueError as error:
        raise ValueError("Token geometry does not match attention") from error
    def match(regions):
        return match_occurrences(labels[regions].ravel(), gc[regions].ravel(),
                                 clipped_lengths=lengths[regions].ravel(), edge_class=edges[regions].ravel(), seed=seed)
    matched = match(np.arange(n_regions))
    results = []
    for cell_type, units in _groups(cell_types, n_units):
        row = {"cell_type": cell_type, "n_metacells": len(units), "n_regions": n_regions,
               "n_tokens_per_region": scores.shape[2], "matching": matched, "auroc": None, "auroc_ci": None,
               "estimate": None, "ci_low": None, "ci_high": None}
        if not matched["n_pairs"]:
            row.update(status="unavailable", reason="no_matched_tokens",
                       bootstrap={"n_requested": n_bootstrap, "n_valid": 0, "seed": seed, "status": "unavailable"})
            results.append(row)
            continue
        estimate = _auroc(scores[units].mean(axis=0).ravel(), matched)
        row.update(status="ok", reason=None, auroc=estimate, estimate=estimate)
        rng = np.random.default_rng(seed)
        samples = np.full((n_bootstrap, 1), np.nan)
        for b in range(n_bootstrap):
            sampled_units = rng.choice(units, len(units), replace=True)
            regions = rng.integers(0, n_regions, n_regions)
            samples[b, 0] = _auroc(scores[sampled_units].mean(axis=0)[regions].ravel(), match(regions))
        row["bootstrap"] = _bootstrap_record(samples, n_bootstrap, seed)
        if row["bootstrap"]["status"] == "ok":
            row["auroc_ci"] = np.quantile(samples[:, 0], [0.025, 0.975]).tolist()
            row["ci_low"], row["ci_high"] = row["auroc_ci"]
        results.append(row)
    return results
