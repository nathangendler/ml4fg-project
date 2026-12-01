import copy
import json

import h5py
import numpy as np
import pytest

from conftest import build_fold
from ml4fg import final_compare as C
from ml4fg import final_eval as F
from ml4fg import metrics as M


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    import ml4fg.folds as folds
    import ml4fg.seqs as seqs

    processed = tmp_path / "data/processed/pbmc"
    monkeypatch.setattr(F, "ROOT", tmp_path)
    monkeypatch.setattr(F, "PROCESSED", processed)
    monkeypatch.setattr(folds, "PROCESSED", processed)
    monkeypatch.setattr(seqs, "PROCESSED", processed)
    rows = [{"split": split, "cell_type": kind, "heldout": kind == "B"} for split, kind in
            [("train", "A"), ("train", "A"), ("train", "C"), ("val", "A"), ("val", "C"),
             ("test", "A"), ("test", "A"), ("test", "B"), ("test", "B")]]
    rng = np.random.default_rng(71)
    profiles = [rng.integers(0, 2, (6 + i, 20)) for i in range(len(rows))]
    fold, atac = build_fold(rows, profiles, ["chr1"] * 8 + ["chr16"] * 2 + ["chr8"] * 5 + ["chr9"] * 5)
    fold["info"] = {"fold": 1, "heldout_lineage": "B cells"}
    mc = fold["metacells"]
    mc.var_names = fold["regions"].peak.to_numpy()
    mc.uns.update(fold["info"] | {"tfs": ["TF1", "TF2"]})
    mc.obsm["tf_counts"] = np.ones((len(mc), 2), dtype=np.float32)
    directory = processed / "folds/fold1"
    directory.mkdir(parents=True)
    (directory / "fold.json").write_text(json.dumps(fold["info"]))
    fold["cells"].to_csv(directory / "cells.tsv.gz", sep="\t")
    mc.write_h5ad(directory / "metacells.h5ad")
    atac.write_h5ad(processed / "atac.h5ad")
    fold["regions"].to_csv(processed / "regions.tsv.gz", sep="\t", index=False)
    with h5py.File(processed / "sequences.h5", "w") as handle:
        handle["onehot"] = np.zeros((20, 1344, 4), dtype=np.uint8)
        handle["peak"] = fold["regions"].peak.to_numpy(dtype="S")
    source = tmp_path / "src/ml4fg/scientific.py"
    source.parent.mkdir(parents=True)
    source.write_text("# frozen scientific source\n")

    def make(seeds=(0,), absent=(), extra_rna=False, fold_numbers=(1,), force_descriptive=False):
        specs = [{"fold": number, "model": model, "seed": seed}
                 for number in fold_numbers for model in C.PRIMARY for seed in seeds]
        if extra_rna:
            specs.append({"fold": 1, "model": "xchrom", "seed": 0})
        protocol = {"schema_version": 1, "status": "frozen", "experiment_id": "fixture",
                    "checkpoint_selection": "minimum validation-metacells x chr16 BCE",
                    "selected_for_budget": specs, "reference_matrix": F.REFERENCE}
        protocol_path = tmp_path / "protocol.json"
        protocol_path.write_text(json.dumps(protocol))
        data, fixture_folds = {}, {}
        for number in fold_numbers:
            fixture = copy.deepcopy(fold)
            fixture["info"] = {"fold": number, "heldout_lineage": F.FOLDS[number]}
            fixture["metacells"].uns.update(fixture["info"])
            directory = processed / "folds" / f"fold{number}"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "fold.json").write_text(json.dumps(fixture["info"]))
            fixture["cells"].to_csv(directory / "cells.tsv.gz", sep="\t")
            fixture["metacells"].write_h5ad(directory / "metacells.h5ad")
            data[str(number)] = {"files": {F.relative(path): F.sha256(path) for path in F.required_files(number)},
                "identity": F.fold_identity(fixture, number),
                "provenance": {"source": "synthetic test", "training_code_revision": "fixture"}}
            fixture_folds[number] = fixture
        full = set(fold_numbers) == {1, 2, 3} and set(seeds) == {0, 1, 2} and not absent
        selection = {"schema_version": 1, "experiment_id": "fixture", "snapshot": "first", "protocol": protocol,
                     "protocol_sha256": F.sha256(protocol_path), "protocol_content_sha256": F.digest(protocol),
                     "source_sha256": {F.relative(source): F.sha256(source)}, "data": data,
                     "selected_complete": not absent, "reference_complete": full,
                     "descriptive_only": force_descriptive or not full,
                     "runs": [spec | {"checkpoint_sha256": F.digest(spec), "data_identity": data[str(spec["fold"])]["identity"]}
                              for spec in specs if (spec["model"], spec["seed"]) not in absent]}
        path = tmp_path / "results/final/experiments/fixture/snapshots/first/model_selection.json"
        F.write_once(path, selection)
        units, regions, _ = F.prediction_ids(fold)
        logits = {}
        for run in selection["runs"]:
            model, seed, number = run["model"], run["seed"], run["fold"]
            values = rng.normal(size=(len(units), len(regions))).astype(np.float32) + np.float32(seed * 2)
            logits.setdefault(model, {})[seed] = values
            out = path.parent / "pbmc" / f"fold{number}"
            metadata = F.save_predictions(out / "preds" / f"{model}_s{seed}.npz", values, fixture_folds[number],
                {"fold": number, "model": model, "seed": seed, "data_identity": data[str(number)]["identity"],
                 "checkpoint_sha256": run["checkpoint_sha256"], "selection_sha256": F.sha256(path),
                 "protocol_sha256": F.sha256(protocol_path)})
            F.write_once(out / f"{model}_s{seed}.metadata.json", metadata)
        return protocol_path, path, fold, logits
    return make


def test_real_bootstrap_exact_targets_weights_probability_average_and_reproducibility(snapshot, monkeypatch):
    protocol, selection, fold, logits = snapshot(seeds=(0, 1), extra_rna=True)
    original = M.paired_bootstrap
    calls = []
    def checked(a, b, obs, units, **kwargs):
        calls.append((a.copy(), b.copy(), obs.copy(), units.copy(), kwargs))
        return original(a, b, obs, units, **kwargs)
    monkeypatch.setattr(M, "paired_bootstrap", checked)
    result, _ = C.compare(protocol, selection, diagnostic=True)
    cell = C.final_cells(fold)[C.GRID]
    test_columns = F.prediction_ids(fold)[2] == "test"
    expected = M.seed_average({model: {seed: values[:, test_columns] for seed, values in logits[model].items()}
                               for model in C.PRIMARY})
    for call, (a, b) in zip(calls, C.PAIRS):
        assert np.array_equal(call[0], expected[a]) and np.array_equal(call[1], expected[b])
        assert np.array_equal(call[2], cell.obs)
        assert call[3].equals(cell.unit_table)
        assert call[4] == {"n_boot": 100, "seed": M.BOOT_SEED, "n_select": M.N_SELECT}
    assert result["seed_coverage"]["1"]["included_seeds"] == [0, 1]
    assert result["ignored_nonprimary_runs"] == ["fold1/xchrom/seed0"]
    assert all(row["n_regions"] == 10 for row in result["rows"])
    second, _ = C.compare(protocol, selection, diagnostic=True)
    assert result == second
    assert result["overall_claim"] == {f"{a}_minus_{b}": None for a, b in C.PAIRS}
    # Averaging logits would produce different answers for these unequal seeds.
    assert not np.allclose(expected["main_reg"], M.sigmoid(np.mean(list(logits["main_reg"].values()), 0)[:, test_columns]))


def test_default_calls_10000_and_reduced_tier_cannot_claim(snapshot, monkeypatch):
    protocol, selection, *_ = snapshot()
    calls = []
    def positive(*args, **kwargs):
        calls.append(kwargs)
        return {"a": {"estimate": .8, "lo": .7, "hi": .9, "descriptive_only": True},
                "b": {"estimate": .1, "lo": 0., "hi": .2, "descriptive_only": True},
                "diff": {"estimate": .7, "lo": .5, "hi": .8}, "n_boot": kwargs["n_boot"],
                "seed": kwargs["seed"], "n_undefined": 0}
    monkeypatch.setattr(M, "paired_bootstrap", positive)
    report, _ = C.compare(protocol, selection)
    assert len(calls) == 2 and all(call["n_boot"] == 10000 for call in calls)
    assert report["selected_complete"] and not report["reference_complete"] and report["descriptive_only"]
    assert all(row["difference_ci_above_zero"] and row["fold_win"] is None for row in report["rows"])
    assert all(claim is None for claim in report["overall_claim"].values())
    frozen = selection.read_bytes()
    existing_evaluation = selection.parent / "pbmc/fold1/evaluation.json"
    existing_evaluation.write_text('{"existing_evaluation": true}\n')
    path = C.write_comparisons(report, selection)
    previous = path.read_bytes(), path.with_suffix(".tsv").read_bytes()
    C.write_comparisons(report, selection)
    assert (path.read_bytes(), path.with_suffix(".tsv").read_bytes()) == previous
    assert selection.read_bytes() == frozen
    assert existing_evaluation.read_text() == '{"existing_evaluation": true}\n'
    assert path.name == "primary_comparisons.json"


@pytest.mark.parametrize("force_descriptive", [False, True])
def test_three_distinct_folds_two_wins_and_zero_bound_rule(snapshot, monkeypatch, force_descriptive):
    protocol, selection, *_ = snapshot(seeds=(0, 1, 2), fold_numbers=(1, 2, 3), force_descriptive=force_descriptive)
    # Pair 1 wins folds 1 and 3; pair 2 wins only fold 1. Lower=0 is not a win.
    bounds = iter([.1, .1, 0., 0., .1, -.1])
    def result(*args, **kwargs):
        lo = next(bounds)
        return {"a": {"estimate": .5, "lo": .4, "hi": .6, "descriptive_only": True},
                "b": {"estimate": .3, "lo": .2, "hi": .4, "descriptive_only": True},
                "diff": {"estimate": .2, "lo": lo, "hi": .3},
                "n_boot": kwargs["n_boot"], "seed": kwargs["seed"], "n_undefined": 0}
    monkeypatch.setattr(M, "paired_bootstrap", result)
    report, _ = C.compare(protocol, selection)
    assert len(report["rows"]) == 6 and report["reference_complete"] and report["selected_complete"]
    assert report["descriptive_only"] is force_descriptive
    assert report["overall_claim"] == {"main_reg_minus_xchrom_tf": None if force_descriptive else True,
                                        "main_reg_minus_adaln_reg": None if force_descriptive else False}
    if force_descriptive:
        assert all(row["fold_win"] is None for row in report["rows"])
    else:
        assert [row["fold_win"] for row in report["rows"]] == [True, True, False, False, True, False]


@pytest.mark.parametrize("change", ["hash", "unit_order", "duplicate_unit", "region_order", "split_order", "checkpoint", "data_identity", "sidecar"])
def test_prediction_identity_corruption_fails_even_incomplete(snapshot, change):
    protocol, selection, *_ = snapshot()
    directory = selection.parent / "pbmc/fold1"
    path = directory / "preds/main_reg_s0.npz"
    sidecar = directory / "main_reg_s0.metadata.json"
    metadata = F.read_json(sidecar)
    if change in {"unit_order", "duplicate_unit", "region_order", "split_order"}:
        with np.load(path) as data:
            values = dict(data)
        key = {"unit_order": "unit_ids", "duplicate_unit": "unit_ids", "region_order": "region_ids", "split_order": "region_splits"}[change]
        values[key] = values[key][::-1] if change != "duplicate_unit" else np.repeat(values[key][:1], len(values[key]))
        np.savez_compressed(path, **values)
        metadata["npz_sha256"] = F.sha256(path)
    elif change == "hash":
        metadata["npz_sha256"] = "wrong"
    elif change == "checkpoint":
        metadata["checkpoint_sha256"] = "same-shape-other-weights"
    elif change == "data_identity":
        metadata["data_identity"]["tf_order_sha256"] = "wrong"
    else:
        metadata["unit_ids_sha256"] = "wrong"
    sidecar.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Prediction|prediction"):
        C.compare(protocol, selection, allow_incomplete=True, diagnostic=True)


@pytest.mark.parametrize("change", ["targets", "weights"])
def test_same_shape_target_or_metacell_weight_drift_fails_before_bootstrap(snapshot, monkeypatch, change):
    import anndata as ad
    protocol, selection, *_ = snapshot()
    path = F.PROCESSED / "folds/fold1/metacells.h5ad"
    mc = ad.read_h5ad(path)
    if change == "weights":
        mc.obs.loc[mc.obs_names[-1], "n_cells"] += 1
    else:
        mc.X.data[0] += 1
    mc.write_h5ad(path)
    monkeypatch.setattr(M, "paired_bootstrap", lambda *a, **k: pytest.fail("drift reached bootstrap"))
    with pytest.raises(ValueError, match="hash"):
        C.compare(protocol, selection, diagnostic=True)


@pytest.mark.parametrize("missing_kind", ["run", "prediction"])
def test_missing_seed_requires_explicit_partial_and_drops_seed_for_all(snapshot, missing_kind):
    protocol, selection, *_ = snapshot(seeds=(0, 1), absent=(("adaln_reg", 1),) if missing_kind == "run" else ())
    if missing_kind == "prediction":
        (selection.parent / "pbmc/fold1/preds/adaln_reg_s1.npz").unlink()
    with pytest.raises(ValueError, match="Missing"):
        C.compare(protocol, selection, diagnostic=True)
    report, _ = C.compare(protocol, selection, allow_incomplete=True, diagnostic=True)
    assert report["seed_coverage"]["1"] == {"included_seeds": [0], "excluded_seeds": [1],
                                               "reason": "missing seed dropped from every primary model"}
    assert len(report["missing"]) == 1 and "adaln_reg/seed1" in report["missing"][0]["run"]
    assert not report["selected_complete"] and report["descriptive_only"]
    assert all(claim is None for claim in report["overall_claim"].values())


@pytest.mark.parametrize("change", ["duplicate", "coverage", "protocol", "source"])
def test_invalid_selection_fails_before_bootstrap(snapshot, monkeypatch, change):
    protocol, path, *_ = snapshot()
    selection = F.read_json(path)
    if change == "duplicate":
        selection["runs"].append(selection["runs"][0])
    elif change == "coverage":
        selection["reference_complete"] = True
    elif change == "protocol":
        selection["protocol"]["selected_for_budget"].pop()
    else:
        F.resolve(next(iter(selection["source_sha256"]))).write_text("# changed\n")
    path.write_text(json.dumps(selection))
    monkeypatch.setattr(M, "paired_bootstrap", lambda *a, **k: pytest.fail("invalid selection reached bootstrap"))
    with pytest.raises(ValueError):
        C.compare(protocol, path, diagnostic=True)


def test_new_analysis_source_is_allowed_but_frozen_artifacts_are_immutable(snapshot):
    protocol, selection, *_ = snapshot()
    original = selection.read_bytes()
    (F.ROOT / "src/ml4fg/new_analysis.py").write_text("# new analysis is not frozen inference\n")
    report, _ = C.compare(protocol, selection, diagnostic=True)
    out = F.ROOT / "data/diagnostic.json"
    C.write_comparisons(report, selection, diagnostic_output=out)
    first_json, first_tsv = out.read_bytes(), out.with_suffix(".tsv").read_bytes()
    C.write_comparisons(report, selection, diagnostic_output=out)
    assert (out.read_bytes(), out.with_suffix(".tsv").read_bytes()) == (first_json, first_tsv)
    assert selection.read_bytes() == original
    changed = copy.deepcopy(report)
    changed["rows"][0]["bootstrap"]["diff"]["estimate"] += .1
    with pytest.raises(ValueError, match="overwrite"):
        C.write_comparisons(changed, selection, diagnostic_output=out)
    with pytest.raises(ValueError, match="outside results"):
        C.write_comparisons(report, selection, diagnostic_output=selection.parent / "primary_comparisons.json")
    assert not (selection.parent / "primary_comparisons.json").exists()


def test_undefined_endpoint_is_null_and_never_a_claim(snapshot, monkeypatch):
    protocol, selection, *_ = snapshot()
    interval = {"estimate": np.nan, "lo": np.nan, "hi": np.nan}
    monkeypatch.setattr(M, "paired_bootstrap", lambda *a, **k: {
        "diff": interval, "a": interval, "b": interval, "n_boot": k["n_boot"], "seed": 0, "n_undefined": 10000})
    report, _ = C.compare(protocol, selection)
    assert report["descriptive_only"]
    assert all(row["status"] == "undefined" and row["bootstrap"]["diff"]["lo"] is None for row in report["rows"])
    assert all(claim is None for claim in report["overall_claim"].values())
    json.dumps(report, allow_nan=False)
