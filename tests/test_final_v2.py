import copy
import hashlib

import numpy as np
import pytest
import torch

from ml4fg import final_eval as F, final_runs as R, final_v2 as V
from ml4fg import train as T, train_xchrom as tx
from ml4fg.folds import fraction_open

CPU = torch.device("cpu")
PILOT_VARIANTS = [{"data": "v2", "size": 30, "deviation": False},
                  {"data": "v2", "size": 30, "deviation": True},
                  {"data": "v2", "size": 10, "deviation": True}]


@pytest.fixture
def protocol():
    return {"schema_version": 2, "experiment_id": "v2-fixture", "status": "draft", "selection": V.SELECTION,
            "data": {f"size{s}/fold{k}": {"files": {}, "identity": {}} for s in V.SIZES for k in (1, 2, 3)},
            "pilot_matrix": [{"fold": 1, "model": m, "seed": 0, "variant": v} for v in PILOT_VARIANTS for m in V.MODELS],
            "final_matrix": {"variant": None},
            "caps_hours": {m: {"30": 4.0, "10": 6.0} for m in V.MODELS},
            "training": {"patience": 10, "data_seed": 0, "max_passes": 50, "completion_rule": "budget_allowed",
                         "source_sha256": F.source_fingerprints()}}


def test_the_run_key_paths_and_identity_include_the_variant(protocol):
    plain, deviation = ({"fold": 1, "model": "main_reg", "seed": 0, "variant": v} for v in PILOT_VARIANTS[:2])
    assert F.run_key(plain) == "fold1/main_reg/seed0/v2-size30-plain"
    assert F.run_key(deviation) == "fold1/main_reg/seed0/v2-size30-deviation"
    assert F.run_key({"fold": 1, "model": "main_reg", "seed": 0}) == "fold1/main_reg/seed0"
    assert R.run_paths(protocol, deviation) == {
        "checkpoint_dir": "data/processed/phase7/v2-fixture/pbmc/fold1/main_reg/v2-size30-deviation/seed0",
        "report_path": "results/phase7/v2-fixture/pbmc/fold1/main_reg/v2-size30-deviation/seed0.json"}
    assert R.architecture("main_reg", deviation["variant"])["deviation"] is True
    assert "deviation" not in R.architecture("main_reg")


def test_the_dry_run_manifest_lists_the_nine_pilot_runs_and_adds_the_final_matrix_once_chosen(protocol, tmp_path):
    path = tmp_path / "run_manifest.json"
    plan = R.write_manifest(protocol, path)
    assert [F.run_key(r) for r in plan["runs"]] == [F.run_key(r) for r in protocol["pilot_matrix"]]
    assert {r["status"] for r in plan["runs"]} == {"planned"} and plan["final_variant"] is None
    assert plan["runs"][3]["checkpoint_dir"].endswith("main_reg/v2-size30-deviation/seed0")
    chosen = copy.deepcopy(protocol)
    chosen["final_matrix"]["variant"] = PILOT_VARIANTS[1]
    grown = R.write_manifest(chosen, path)
    assert len(grown["runs"]) == 9 + 6 and grown["final_variant"] == PILOT_VARIANTS[1]
    assert grown["runs"][:9] == plan["runs"]
    assert {(r["fold"], r["model"]) for r in grown["runs"][9:]} == {(f, m) for f in (2, 3) for m in V.MODELS}
    other = copy.deepcopy(protocol)
    other["final_matrix"]["variant"] = PILOT_VARIANTS[2]
    with pytest.raises(ValueError, match="final variant"):
        R.write_manifest(other, path)
    changed = copy.deepcopy(chosen)
    changed["training"]["max_passes"] += 1
    with pytest.raises(ValueError, match="different scientific protocol"):
        R.write_manifest(changed, path)


@pytest.mark.parametrize("change, message", [
    (lambda p: p["pilot_matrix"].pop(), "matched trio"),
    (lambda p: p["pilot_matrix"][0]["variant"].update(size=20), "Invalid run variant"),
    (lambda p: p["final_matrix"].update(variant={"data": "v2", "size": 10, "deviation": False}), "pilot variants"),
    (lambda p: p["selection"].update(n_regions=4000), "selection rule"),
    (lambda p: p["caps_hours"]["xchrom_tf"].update({"10": 0}), "max_hours cap"),
    (lambda p: p["data"].pop("size10/fold1"), "Missing data entry"),
])
def test_the_protocol_rejects_incomplete_or_inconsistent_declarations(protocol, change, message):
    bad = copy.deepcopy(protocol)
    bad["selection"] = dict(bad["selection"])
    change(bad)
    with pytest.raises(ValueError, match=message):
        V.check_protocol(bad)


def test_production_and_throughput_pilots_refuse_a_draft_v2_protocol(protocol, tmp_path):
    run = protocol["pilot_matrix"][0]
    with pytest.raises(ValueError, match="frozen"):
        R.run_one(protocol, run)
    with pytest.raises(ValueError, match="throughput pilot"):
        R.run_one(protocol, run, smoke=2, pilot=True, scratch_dir=tmp_path)


def test_the_selection_grid_is_validation_metacells_by_a_fixed_subset_of_training_chromosome_regions():
    columns = V.selection_columns(84473)
    assert len(columns) == len(set(columns)) == 8000 and np.all(np.diff(columns) > 0) and columns[-1] < 84473
    assert columns[:5].tolist() == [1, 15, 18, 19, 25] and columns[-3:].tolist() == [84467, 84468, 84471]
    assert hashlib.sha256(columns.astype(np.int64).tobytes()).hexdigest() == (
        "c48cd09d5fea6c2b0dfd3df0594fbe8cdc27a3b13f493cf7aeea32bc3ded240a")
    np.testing.assert_array_equal(V.selection_columns(84473), columns)
    np.testing.assert_array_equal(V.selection_columns(12), np.arange(12))
    fold = R.synthetic_fold(1)
    mc, regions = fold["metacells"], fold["regions"]
    val, train_units = (np.flatnonzero(mc.obs["split"].eq(s)) for s in ("val", "train"))
    train_regions = np.flatnonzero(regions["split"].eq("train"))
    picked = train_regions[V.selection_columns(len(train_regions))]
    frac = fraction_open(mc).toarray()
    transformer = R.selection_pairs(T.fold_data(fold, CPU))
    xchrom = R.selection_tuple(tx.gate_data(fold, "tf", 10**9, 0))
    np.testing.assert_allclose(transformer.y.numpy(), frac[val][:, picked], rtol=1e-6)
    np.testing.assert_allclose(xchrom[1], frac[val][:, picked], rtol=1e-6)
    np.testing.assert_array_equal(transformer.seqs.numpy(), fold["sequences"][picked])
    np.testing.assert_array_equal(xchrom[0], fold["sequences"][picked])
    mean = frac[train_units][:, picked].mean(0)
    np.testing.assert_allclose(transformer.offset.numpy(), np.log(mean / (1 - mean)), rtol=1e-5)
    np.testing.assert_array_equal(xchrom[3], transformer.offset.numpy())
    assert set(regions.loc[picked, "chrom"]) == {"chr1"} and set(mc.obs["split"].iloc[val]) == {"val"}


@pytest.mark.parametrize("variant", PILOT_VARIANTS, ids=F.variant_key)
@pytest.mark.parametrize("model", V.MODELS)
def test_each_pilot_run_trains_saves_and_resumes_on_a_synthetic_fold(protocol, tmp_path, model, variant):
    run = {"fold": 1, "model": model, "seed": 0, "variant": variant}
    report = R.run_one(protocol, run, smoke=2, scratch_dir=tmp_path / "run")
    assert report["variant"] == report["identity"]["variant"] == variant
    assert report["identity"]["architecture"]["deviation"] is variant["deviation"]
    assert report["model_of_record"] == V.SELECTION["rule"]
    selection = report["selection"]
    assert (selection["n_units"], selection["n_regions"], selection["seed"]) == (4, 16, 0)
    fold = R.synthetic_fold(1)
    picked = fold["regions"]["peak"][fold["regions"]["split"].eq("train")].to_numpy(str)
    assert selection["region_ids_sha256"] == F.digest(picked.tolist())
    for row in report["history"]:
        assert np.isfinite(row["val_bce"]) and -1 <= row["val_pearson"] <= 1
    resumed = R.run_one(protocol, run | {"resume": True}, smoke=2, scratch_dir=tmp_path / "run")
    assert resumed["history"] == report["history"] and resumed["checkpoint_sha256"] == report["checkpoint_sha256"]
