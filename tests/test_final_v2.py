import copy
import hashlib

import h5py
import numpy as np
import pytest
import scipy.sparse as sp
import torch

from conftest import build_fold
from ml4fg import final_eval as F, final_inference as FI, final_runs as R, final_v2 as V
from ml4fg import grid as G, train as T, train_xchrom as tx
from ml4fg.folds import fraction_open
from ml4fg.model import AdaLNModel, CrossAttnModel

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
def test_each_pilot_run_trains_saves_resumes_and_is_scored_on_a_synthetic_fold(protocol, tmp_path, model, variant):
    run = {"fold": 1, "model": model, "seed": 0, "variant": variant}
    report = R.run_one(protocol, run, smoke=2, scratch_dir=tmp_path / "run")
    assert report["variant"] == report["identity"]["variant"] == variant
    assert report["identity"]["architecture"]["deviation"] is variant["deviation"]
    assert report["model_of_record"] == V.SELECTION["rule"]
    selection = report["selection"]
    assert (selection["n_units"], selection["n_regions"], selection["seed"]) == (4, 16, 0)
    fold, atac = R.synthetic_atac(1)
    picked = fold["regions"]["peak"][fold["regions"]["split"].eq("train")].to_numpy(str)
    assert selection["region_ids_sha256"] == F.digest(picked.tolist())
    for row in report["history"]:
        assert np.isfinite(row["val_bce"]) and -1 <= row["val_pearson"] <= 1
    resumed = R.run_one(protocol, run | {"resume": True}, smoke=2, scratch_dir=tmp_path / "run")
    assert resumed["history"] == report["history"] and resumed["checkpoint_sha256"] == report["checkpoint_sha256"]
    entry = {"model": model, "seed": 0, "variant": variant, "config": report["config"],
             "checkpoint_path": report["checkpoint_path"], "checkpoint_sha256": report["checkpoint_sha256"]}
    train = np.flatnonzero(fold["regions"]["split"].eq("train"))
    replay = FI.validation_replay(fold, entry, columns=train[V.selection_columns(len(train))])
    assert replay["grid"] == "val_metacells_x_selection" and replay["status"] == "pass"
    assert replay["float32_absolute_difference"] < 1e-6
    output = F.score_fold(fold, 1, [V.scored_run(entry, {"fold": 1})], tmp_path / "eval", {"fold": 1},
                          cells_atac=G.cell_atac(fold, atac))
    evaluation = F.read_json(output)
    name = f"{model}_s0_{F.variant_key(variant)}"
    metadata = F.read_json(tmp_path / "eval" / f"{name}.metadata.json")
    assert metadata["variant"] == variant
    assert metadata["offsets"] == (FI.OFFSETS if variant["deviation"] else None)
    held = evaluation["models"][name]["grids"]["test_metacells_x_chr8_chr9"]["strata"]["heldout"]
    assert held["n_units"] == 4 and held["n_regions"] == 4
    assert {r["model"] for r in F.heldout_headline(evaluation)} == {name, "region_mean", "type_mean", "rna_knn"}


@pytest.fixture
def tiny():
    """Train units 0 and 1 (two cells each), test units 2 and 3; regions chr1, chr8, chr1, chr9, chr16. Region 0's
    training-metacell mean is 0.25 and region 2's is 0.5."""
    rows = [{"split": s, "cell_type": "T", "heldout": False} for s in ("train", "train", "test", "test")]
    zeros = np.zeros((2, 5), np.uint8)
    first, second = zeros.copy(), zeros.copy()
    first[0, [0, 2]] = 1
    second[0, 2] = 1
    fold, _ = build_fold(rows, [first, second, zeros, zeros], ["chr1", "chr8", "chr1", "chr9", "chr16"])
    mc = fold["metacells"]
    mc.obs["rna_total"] = 100.0
    mc.obsm["tf_counts"] = np.array([[1, 3, 0], [0, 2, 4], [5, 0, 1], [3, 0, 2]], np.float32)
    mc.uns["tfs"] = ["TF0", "TF1", "TF2"]
    fold["sequences"] = np.eye(4, dtype=np.uint8)[np.random.default_rng(3).integers(0, 4, (5, 1344))]
    return fold


@pytest.mark.parametrize("name", V.MODELS)
def test_a_deviation_model_uses_observed_offsets_on_training_chromosomes_and_its_mean_head_on_chr8_chr9(tmp_path, tiny, name):
    torch.manual_seed(0)
    model = {"main_reg": lambda: CrossAttnModel(3, dropout=.2, deviation=True),
             "adaln_reg": lambda: AdaLNModel(3, dropout=.2, deviation=True),
             "xchrom_tf": lambda: tx.build(3, deviation=True)}[name]()
    weights = model.state_dict()
    last = max(k for k in weights if k.startswith("mean_head.") and k.endswith(".weight"))
    weights[last].zero_()
    weights[last.replace("weight", "bias")].fill_(0.7)
    loop = {"best_state": weights, "best": .2, "history": [{"step" if name != "xchrom_tf" else "epoch": 1, "val_bce": .2}]}
    state = {"config": {"seed": 0}} | (loop if name != "xchrom_tf" else {"loop": loop})
    path = tmp_path / "selected.pt"
    torch.save(state, path)
    run = {"model": name, "variant": PILOT_VARIANTS[1], "checkpoint_path": str(path),
           "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    logits = FI.infer_run(tiny, run)
    np.testing.assert_allclose(logits, np.tile([np.log(1 / 3), 0.7, 0.0, 0.7], (2, 1)), atol=1e-6)
    mc = tiny["metacells"]
    mc.X = sp.csr_matrix(np.vstack([mc.X.toarray()[:2], np.full((2, 5), 2)]).astype(np.int32))
    np.testing.assert_array_equal(FI.infer_run(tiny, run), logits)
    with pytest.raises(RuntimeError):
        FI.infer_run(tiny, run | {"variant": PILOT_VARIANTS[0]})


def test_raw_cell_atac_maps_fold_cells_through_the_raw_peak_columns(tmp_path):
    rows = [{"split": s, "cell_type": t, "heldout": False} for s, t in [("train", "A"), ("test", "B"), ("val", "A")]]
    rng = np.random.default_rng(5)
    profiles = [(rng.uniform(size=(3, 6)) < .5).astype(np.uint8) for _ in rows]
    fold, atac = build_fold(rows, profiles, ["chr1", "chr8", "chr16", "chr1", "chr9", "chr2"])
    expected = G.cell_atac(fold, atac).toarray()
    genes, extra = 4, ["spare0", "spare1"]
    peaks = atac.X.toarray()
    counts = np.hstack([rng.integers(0, 3, (peaks.shape[0], genes)), peaks * rng.integers(1, 4, peaks.shape)])
    barcodes = np.concatenate([atac.obs_names.to_numpy(str), extra])
    counts = np.vstack([counts, rng.integers(0, 2, (2, counts.shape[1]))])
    csc = sp.csc_matrix(counts.T)
    with h5py.File(tmp_path / "raw.h5", "w") as f:
        m = f.create_group("matrix")
        m["barcodes"] = barcodes.astype("S")
        m["data"], m["indices"], m["indptr"] = csc.data.astype(np.int32), csc.indices.astype(np.int64), csc.indptr
        m["shape"] = np.array(csc.shape, np.int32)
        m["features/feature_type"] = np.array([b"Gene Expression"] * genes + [b"Peaks"] * peaks.shape[1])
    np.testing.assert_array_equal(V.raw_cell_atac(fold, tmp_path / "raw.h5", chunk=4).toarray(), expected)


def test_the_headline_table_takes_the_held_out_stratum_and_the_cross_fitted_contrast():
    metrics = {"all": {"pearson_mean": .1, "auroc_mean": .6, "auprc_mean": .3, "bce": .4}}
    ceilings = {"all": {"pearson_ceiling_mean": .5, "oracle_auroc_mean": .9, "oracle_auprc_mean": .7, "oracle_bce": .2}}
    combined = {"metrics": {"differential": {"contrast": .25}}, "ceilings": {"differential": {"contrast_ceiling": .8}}}
    grid = {"strata": {"heldout": {"status": "available", "n_units": 4, "metrics": metrics, "ceilings": ceilings},
                       "combined": combined}}
    evaluation = {"fold": 2, "models": {"main_reg_s0": {"grids": {"test_metacells_x_chr8_chr9": grid}}},
                  "baselines": {"type_mean": {"grids": {"test_metacells_x_chr8_chr9": {
                      "role": "oracle", "strata": {"heldout": {"status": "unavailable", "n_units": 0},
                                                   "combined": {"status": "partial"}}}}}}}
    model, baseline = F.heldout_headline(evaluation)
    assert model == {"fold": 2, "model": "main_reg_s0", "role": "model", "grid": "test_metacells_x_chr8_chr9",
                     "status": "available", "n_heldout_units": 4, "pearson": .1, "auroc": .6, "auprc": .3, "bce": .4,
                     "contrast": .25, "pearson_ceiling": .5, "auroc_ceiling": .9, "auprc_ceiling": .7,
                     "bce_ceiling": .2, "contrast_ceiling": .8}
    assert baseline["role"] == "oracle" and baseline["status"] == "unavailable"
    assert all(baseline[k] is None for k in ("pearson", "auroc", "auprc", "bce", "contrast", "pearson_ceiling"))
