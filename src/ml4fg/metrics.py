"""Step 2.1 metrics. Every scorer takes predicted and observed fraction-open matrices of shape (units, regions)
and a unit table with columns cell_type, heldout and n_cells (metacells.obs has all three)."""
import numpy as np
import pandas as pd
import scipy.sparse as sp

ASSIGNMENT_SEEDS = tuple(range(20))
HALF_SPLIT_SEEDS = tuple(range(100, 120))
N_SELECT = 2000
VARIABLE_FRACTION = 0.1
N_BOOT = 10_000
BOOT_SEED = 0
EPS = 1e-7
METRICS = ("pearson", "auroc", "auprc")


def _constant(X, axis=0):
    return X.max(axis) == X.min(axis)


def _corr(P, O, axis=0, undefined=0.0):
    """Pearson along `axis`; `undefined` where either side is constant."""
    P = P - P.mean(axis, keepdims=True)
    O = O - O.mean(axis, keepdims=True)
    num = (P * O).sum(axis)
    den = np.sqrt((P * P).sum(axis) * (O * O).sum(axis))
    out = np.full(num.shape, undefined, dtype=np.float64)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def corr_cols(pred, obs, undefined=0.0):
    """Per-column Pearson across rows. A constant prediction has no information across units and scores 0;
    exact constancy is tested with max == min, since a float mean of a constant column need not equal it."""
    r = _corr(pred, obs, 0, undefined)
    r[_constant(pred) | _constant(obs)] = undefined
    return r


def roc_pr_cols(scores, pos, neg):
    """Weighted AUROC and average precision per column, with tied scores merged into one threshold as in
    sklearn's `roc_auc_score` and `average_precision_score`."""
    n = scores.shape[0]
    if n == 0:
        return np.full(scores.shape[1], np.nan), np.full(scores.shape[1], np.nan)
    order = np.argsort(-scores, axis=0, kind="stable")
    s = np.take_along_axis(scores, order, 0)
    tp = np.cumsum(np.take_along_axis(pos, order, 0), 0)
    fp = np.cumsum(np.take_along_axis(neg, order, 0), 0)
    group_end = np.ones(s.shape, bool)
    group_end[:-1] = s[1:] != s[:-1]
    last = np.minimum.accumulate(np.where(group_end, np.arange(n)[:, None], n)[::-1], 0)[::-1]
    tp = np.take_along_axis(tp, last, 0)
    fp = np.take_along_axis(fp, last, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        tpr = np.vstack([np.zeros((1, s.shape[1])), tp / tp[-1]])
        fpr = np.vstack([np.zeros((1, s.shape[1])), fp / fp[-1]])
        auroc = (np.diff(fpr, axis=0) * (tpr[1:] + tpr[:-1]) / 2).sum(0)
        auprc = (np.diff(tpr, axis=0) * tp / (tp + fp)).sum(0)
    return auroc, auprc


def as_prediction(pred):
    """Predictions are scored at float32 precision, as models emit them, so a float64 baseline and a float32
    model are judged on the same ties and constant columns."""
    pred = np.asarray(pred, np.float32)
    assert np.isfinite(pred).all(), "predictions must be finite"
    return pred.astype(np.float64)


def _summary(out, name, v):
    out[f"{name}_mean"] = float(np.mean(v)) if len(v) else np.nan
    out[f"{name}_median"] = float(np.median(v)) if len(v) else np.nan


def score(pred, obs) -> dict:
    """Per-region metrics across units, summarized by mean and median over regions that vary across units,
    plus pooled AUROC, auPR and BCE over all (unit, region) pairs.

    AUROC and auPR score the metacell prediction against its member cells' 0/1 labels with each member cell
    weighted 1/n_cells, so every metacell has equal weight; a metacell then carries positive weight equal to
    its observed fraction and negative weight one minus it, and only the fraction is needed."""
    pred = as_prediction(pred)
    obs = np.asarray(obs, np.float64)
    const = _constant(obs)
    p, o = pred[:, ~const], obs[:, ~const]
    out = {"n_units": int(obs.shape[0]), "n_regions": int(o.shape[1]), "n_constant": int(const.sum()),
           "n_constant_pred": int(_constant(p).sum())}
    auroc, auprc = roc_pr_cols(p, o, 1 - o)
    for name, v in zip(METRICS, (corr_cols(p, o), auroc, auprc)):
        _summary(out, name, v)
    flat_p, flat_o = pred.reshape(-1, 1), obs.reshape(-1, 1)
    pa, pp = roc_pr_cols(flat_p, flat_o, 1 - flat_o)
    out["pooled_auroc"], out["pooled_auprc"] = float(pa[0]), float(pp[0])
    q = np.clip(pred, EPS, 1 - EPS)
    out["bce"] = float(-(obs * np.log(q) + (1 - obs) * np.log1p(-q)).mean())
    return out


def lineage_diff(Y, w, heldout):
    """Cell-weighted held-out-lineage mean minus cell-weighted seen-type mean, per region (w = cells per unit)."""
    w = np.asarray(w, np.float64)
    return w[heldout] @ Y[heldout] / w[heldout].sum() - w[~heldout] @ Y[~heldout] / w[~heldout].sum()


def contrast(pred, obs, n_cells, heldout) -> float:
    """Pearson across regions of predicted vs observed (held-out-lineage mean minus seen-type mean)."""
    d_pred = lineage_diff(np.asarray(pred, np.float64), n_cells, heldout)
    d_obs = lineage_diff(np.asarray(obs, np.float64), n_cells, heldout)
    return float(corr_cols(d_pred[:, None], d_obs[:, None])[0])


def _unit_arrays(units: pd.DataFrame):
    return units["cell_type"].astype(str).to_numpy(), units["heldout"].to_numpy(bool), units["n_cells"].to_numpy(np.float64)


def assign_halves(cell_type, seeds=ASSIGNMENT_SEEDS) -> np.ndarray:
    """(len(seeds), units) array of 0/1. Within each cell type (sorted), units are permuted and dealt to
    alternating halves from a random starting half, so whole metacells of every type go to both halves."""
    cell_type = np.asarray(cell_type).astype(str)
    halves = np.zeros((len(seeds), len(cell_type)), np.int8)
    for i, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        for t in sorted(set(cell_type)):
            perm = rng.permutation(np.where(cell_type == t)[0])
            halves[i, perm] = (np.arange(len(perm)) + rng.integers(2)) % 2
    return halves


def top_regions(abs_diff, k):
    return np.argsort(-abs_diff, axis=-1, kind="stable")[..., :k]


def _has_both(heldout):
    return bool(heldout.any() and (~heldout).any())


def crossfit_pairs(obs, units, halves, n_select=N_SELECT):
    """For each assignment and each selection half h: the selected regions (top |observed lineage diff| in
    half h) and the scoring units (the other half). None when either half lacks either stratum."""
    _, heldout, n = _unit_arrays(units)
    obs = np.asarray(obs, np.float64)
    pairs = []
    for row in halves:
        for h in (0, 1):
            pick, scored = row == h, row != h
            if not (_has_both(heldout[pick]) and _has_both(heldout[scored])):
                pairs.append(None)
                continue
            sel = top_regions(np.abs(lineage_diff(obs[pick], n[pick], heldout[pick])), n_select)
            pairs.append((sel, scored))
    return pairs


def _mean_dicts(rows):
    rows = [r for r in rows if r is not None]
    if not rows:
        return {"n_pairs": 0}
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]} | {"n_pairs": len(rows)}


def crossfit(pred, obs, units, halves, n_select=N_SELECT) -> dict:
    """Lineage-differential set, cross-fitted: select on one half, score the other, swap; average the two
    within each assignment, then over assignments (an equal mean over all pairs, since each has two)."""
    _, heldout, n = _unit_arrays(units)
    pred = np.asarray(pred, np.float64)
    obs = np.asarray(obs, np.float64)
    rows = []
    for pair in crossfit_pairs(obs, units, halves, n_select):
        if pair is None:
            rows.append(None)
            continue
        sel, s = pair
        p, o = pred[s][:, sel], obs[s][:, sel]
        rows.append(score(p, o) | {"contrast": contrast(p, o, n[s], heldout[s])})
    return _mean_dicts(rows)


def variable_regions(obs_train, train_units: pd.DataFrame, fraction=VARIABLE_FRACTION) -> np.ndarray:
    """Top `fraction` of the given regions by variance across training cell types of each type's mean
    accessibility over its training cells (cell-weighted over training metacells)."""
    obs_train = np.asarray(obs_train, np.float64)
    types, _, n = _unit_arrays(train_units)
    means = np.vstack([n[types == t] @ obs_train[types == t] / n[types == t].sum() for t in sorted(set(types))])
    keep = np.zeros(obs_train.shape[1], bool)
    keep[top_regions(means.var(0), int(round(fraction * obs_train.shape[1])))] = True
    return keep


def evaluate(pred, obs, units: pd.DataFrame, variable=None, halves=None, n_select=N_SELECT) -> dict:
    """Metrics on all regions, the variable set (boolean column mask) and, when units hold both held-out and
    seen-type metacells, the contrast and the cross-fitted lineage-differential set."""
    _, heldout, n = _unit_arrays(units)
    pred = np.asarray(pred, np.float64)
    obs = np.asarray(obs, np.float64)
    sets = {"all": np.ones(obs.shape[1], bool)} | ({} if variable is None else {"variable": np.asarray(variable, bool)})
    out = {}
    for name, cols in sets.items():
        out[name] = score(pred[:, cols], obs[:, cols])
        if _has_both(heldout):
            out[name]["contrast"] = contrast(pred[:, cols], obs[:, cols], n, heldout)
    if _has_both(heldout):
        halves = assign_halves(units["cell_type"]) if halves is None else halves
        out["differential"] = crossfit(pred, obs, units, halves, n_select)
    return out


def half_split(cell_atac, cell_unit, n_units, seed):
    """Split each unit's member cells into two random halves (first len // 2 of a permutation, units in
    order, as in bench/review-probes/ceil.py). Returns fractions Y1, Y2, half sizes n1, n2, and the mask of
    units with at least 2 cells (the others have NaN rows)."""
    cell_unit = np.asarray(cell_unit)
    rng = np.random.default_rng(seed)
    rows, cols = [[], []], [[], []]
    for u in range(n_units):
        members = rng.permutation(np.where(cell_unit == u)[0])
        if len(members) < 2:
            continue
        h = len(members) // 2
        for j, part in enumerate((members[:h], members[h:])):
            rows[j] += [u] * len(part)
            cols[j] += part.tolist()
    out = []
    for j in (0, 1):
        M = sp.csr_matrix((np.ones(len(rows[j])), (rows[j], cols[j])), shape=(n_units, cell_atac.shape[0]))
        size = np.asarray(M.sum(1)).ravel()
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append((np.asarray((M @ cell_atac).todense(), np.float64) / size[:, None], size))
    (Y1, n1), (Y2, n2) = out
    return Y1, Y2, n1, n2, n1 > 0


def _sqrt_sb(r):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(np.maximum(0, 2 * r / (1 + r)))


class _Ceiling:
    """Accumulates per-region half-vs-half r and the contrast r over half-splits for one (units, regions) cell."""

    def __init__(self, n_regions):
        self.r_sum = np.zeros(n_regions)
        self.r_count = np.zeros(n_regions)
        self.n_splits = 0
        self.contrast_r = []

    def add(self, Y1, Y2, n1, n2, heldout):
        r = corr_cols(Y1, Y2, undefined=np.nan)
        ok = ~np.isnan(r)
        self.r_sum[ok] += r[ok]
        self.r_count[ok] += 1
        self.n_splits += 1
        if _has_both(heldout):
            self.contrast_r.append(float(corr_cols(lineage_diff(Y1, n1, heldout)[:, None], lineage_diff(Y2, n2, heldout)[:, None], np.nan)[0]))

    def result(self):
        with np.errstate(invalid="ignore"):
            ceiling = _sqrt_sb(self.r_sum / self.r_count)
        every = self.r_count == self.n_splits
        out = {"n_regions": len(ceiling), "n_undefined": int(np.isnan(ceiling).sum()), "n_defined_every_split": int(every.sum())}
        _summary(out, "pearson_ceiling", ceiling[~np.isnan(ceiling)])
        _summary(out, "pearson_ceiling_every_split", ceiling[every])
        r = np.array(self.contrast_r)
        if len(r):
            out["contrast_ceiling"] = float(_sqrt_sb(np.mean(r[~np.isnan(r)]))) if (~np.isnan(r)).any() else np.nan
        return out


def ceilings(obs, units, cell_atac, cell_unit, variable=None, halves=None, seeds=HALF_SPLIT_SEEDS, n_select=N_SELECT) -> dict:
    """Noise ceilings for the region sets of `evaluate`: per-region Pearson and contrast from member-cell
    half-splits (r averaged over splits, then sqrt(max(0, 2r / (1 + r))) per region), and the AUROC / auPR
    oracle that predicts each metacell's own observed fraction. Regions constant in `obs` across the units
    are excluded, as in the metric. cell_atac: (cells, regions) 0/1 for the cells in cell_unit (unit index,
    -1 for none)."""
    _, heldout, _ = _unit_arrays(units)
    obs = np.asarray(obs, np.float64)
    cell_atac = sp.csr_matrix(cell_atac, dtype=np.float64)
    sets = {"all": np.ones(obs.shape[1], bool)} | ({} if variable is None else {"variable": np.asarray(variable, bool)})
    cols = {name: np.where(m & ~_constant(obs))[0] for name, m in sets.items()}
    acc = {name: _Ceiling(len(c)) for name, c in cols.items()}
    pairs = []
    if _has_both(heldout):
        halves = assign_halves(units["cell_type"]) if halves is None else halves
        for pair in crossfit_pairs(obs, units, halves, n_select):
            if pair is not None:
                sel, s = pair
                pair = (sel[~_constant(obs[s][:, sel])], s)
            pairs.append(pair)
    acc_pairs = [None if p is None else _Ceiling(len(p[0])) for p in pairs]
    n_skipped = None
    for seed in seeds:
        Y1, Y2, n1, n2, ok = half_split(cell_atac, cell_unit, obs.shape[0], seed)
        n_skipped = int((~ok).sum())
        for name, c in cols.items():
            acc[name].add(Y1[ok][:, c], Y2[ok][:, c], n1[ok], n2[ok], heldout[ok])
        for pair, a in zip(pairs, acc_pairs):
            if pair is not None:
                sel, s = pair
                k = s & ok
                a.add(Y1[k][:, sel], Y2[k][:, sel], n1[k], n2[k], heldout[k])
    oracle = evaluate(obs, obs, units, variable, halves, n_select)
    keep = [f"{m}_{s}" for m in ("auroc", "auprc") for s in ("mean", "median")] + ["pooled_auroc", "pooled_auprc", "bce"]
    out = {}
    for name in cols:
        out[name] = acc[name].result() | {"n_skipped_units": n_skipped} | {f"oracle_{k}": oracle[name][k] for k in keep}
    if pairs:
        out["differential"] = _mean_dicts([None if a is None else a.result() for a in acc_pairs]) | {"n_skipped_units": n_skipped} | {
            f"oracle_{k}": oracle["differential"][k] for k in keep}
    return out


def _crossfit_contrast(Ys, n, heldout, halves, c, ridx, n_select):
    """Primary-endpoint statistic for each prediction in Ys[1:] against Ys[0] (observed), with unit
    multiplicities c and region resample ridx. A copy of a metacell keeps that metacell's half."""
    A, U = halves.shape
    M = np.zeros((A, 2, 2, U))
    for h in (0, 1):
        M[:, h, 0] = (halves == h) & heldout
        M[:, h, 1] = (halves == h) & ~heldout
    W = M * (c * n)
    total = W.sum(-1)
    ok = (total > 0).all(-1)
    ok = ok & ok[:, ::-1]
    diffs = []
    for Y in Ys:
        m = (W.reshape(-1, U) @ Y[:, ridx]).reshape(A, 2, 2, -1) / np.where(total > 0, total, 1)[..., None]
        diffs.append(m[:, :, 0] - m[:, :, 1])
    sel = top_regions(np.abs(diffs[0]), n_select)
    scored_obs = np.take_along_axis(diffs[0][:, ::-1], sel, -1)
    out = []
    for d in diffs[1:]:
        scored = np.take_along_axis(d[:, ::-1], sel, -1)
        r = _corr(scored, scored_obs, axis=-1)
        r[_constant(scored, -1) | _constant(scored_obs, -1)] = 0.0
        out.append(float(np.mean(r[ok])) if ok.any() else np.nan)
    return out


def paired_bootstrap(pred_a, pred_b, obs, units, halves=None, n_boot=N_BOOT, seed=BOOT_SEED, n_select=N_SELECT, rng=None) -> dict:
    """Paired bootstrap 95% percentile interval of the primary endpoint (cross-fitted contrast) for a minus b.
    Each replicate resamples metacells within the held-out and seen strata and regions with one resample
    shared by both models and all assignments, then redoes selection and scoring. The single-model intervals
    are descriptive only: selection is redone on resampled data, so they sit low, and the win rule uses only
    the difference. `rng` replaces `default_rng(seed)` in tests."""
    _, heldout, n = _unit_arrays(units)
    halves = assign_halves(units["cell_type"]) if halves is None else np.asarray(halves)
    Ys = [np.asarray(obs, np.float64), as_prediction(pred_a), as_prediction(pred_b)]
    U, R = Ys[0].shape
    strata = [np.where(heldout)[0], np.where(~heldout)[0]]
    point = _crossfit_contrast(Ys, n, heldout, halves, np.ones(U), np.arange(R), n_select)
    rng = np.random.default_rng(seed) if rng is None else rng
    reps = np.empty((n_boot, 2))
    for b in range(n_boot):
        c = np.zeros(U)
        for s in strata:
            np.add.at(c, rng.choice(s, len(s)), 1)
        reps[b] = _crossfit_contrast(Ys, n, heldout, halves, c, rng.integers(0, R, R), n_select)

    def interval(est, x):
        lo, hi = np.nanpercentile(x, [2.5, 97.5])
        return {"estimate": est, "lo": float(lo), "hi": float(hi)}

    return {"diff": interval(point[0] - point[1], reps[:, 0] - reps[:, 1]),
            "a": interval(point[0], reps[:, 0]) | {"descriptive_only": True},
            "b": interval(point[1], reps[:, 1]) | {"descriptive_only": True},
            "n_boot": n_boot, "seed": seed, "n_undefined": int(np.isnan(reps).any(1).sum())}


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, np.float64)))


def seed_average(logits_by_model: dict) -> dict:
    """{model: {seed: logits}} to {model: mean sigmoid probability}, equal weight per seed, over the seed
    indices every compared model has; a seed missing from one model is dropped for all."""
    seeds = sorted(set.intersection(*(set(d) for d in logits_by_model.values())))
    assert seeds, "no seed shared by every model"
    return {m: np.mean([sigmoid(d[s]) for s in seeds], 0) for m, d in logits_by_model.items()}


def fold_win(boot: dict) -> bool:
    """A comparison wins in a fold when the 95% interval of the difference lies strictly above 0."""
    return bool(boot["diff"]["lo"] > 0)


def overall_claim(wins) -> bool:
    """The claim needs a fold win in at least 2 of the 3 PBMC folds."""
    wins = list(wins)
    assert len(wins) == 3, "one result per PBMC fold"
    return sum(map(bool, wins)) >= 2
