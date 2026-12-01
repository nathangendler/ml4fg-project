import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from ml4fg.interpretation import motifs as M


def matrix(consensus="ACGTAACG", name="SYN"):
    return {"matrix_id": "MA0000.1", "name": name, "collection": "CORE",
            "species": [{"tax_id": 9606}],
            "pfm": {b: [100 if c == b else 0 for c in consensus] for b in "ACGT"}}


def encoded(text):
    seq = np.zeros((1344, 4), dtype=np.uint8)
    for i, base in enumerate(text):
        if base in "ACGT":
            seq[i, "ACGT".index(base)] = 1
    return seq


def test_nominal_footprints_match_independent_discrete_stem_propagation():
    # Propagate input-coordinate support through each actual conv and pooling
    # operation, dropping padded coordinates at every stage.
    bounds = [(i, i + 1) for i in range(1344)]

    def layer(bounds, width, stride, padding):
        length = (len(bounds) + 2 * padding - width) // stride + 1
        out = []
        for i in range(length):
            valid = [bounds[j] for j in range(i * stride - padding, i * stride - padding + width)
                     if 0 <= j < len(bounds)]
            out.append((min(b[0] for b in valid), max(b[1] for b in valid)))
        return out

    bounds = layer(layer(bounds, 17, 1, 8), 3, 3, 1)
    for _ in range(4):
        bounds = layer(layer(bounds, 5, 1, 2), 2, 2, 0)
    np.testing.assert_array_equal(M.token_intervals(), bounds)
    assert bounds[0] == (0, 145) and bounds[-1] == (1197, 1344)


def test_scanner_both_strands_whole_hit_containment_and_n_exclusion():
    consensus = "ACGTAACG"
    reverse = consensus.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    specs = [(137, consensus), (138, consensus), (300, reverse), (300, "ACGN AACG".replace(" ", ""))]
    seqs = np.stack([encoded("N" * start + text) for start, text in specs])
    scan = M.scan_sequences(seqs, {"SYN": [matrix()]}, [.25] * 4)
    np.testing.assert_array_equal(scan["region_labels"]["SYN"], [True, True, True, False])
    intervals = M.token_intervals()
    for i, (start, _) in enumerate(specs[:3]):
        expected = (intervals[:, 0] <= start) & (start + 8 <= intervals[:, 1])
        np.testing.assert_array_equal(scan["token_labels"]["SYN"][i], expected)
    assert scan["token_labels"]["SYN"][0, 0] and not scan["token_labels"]["SYN"][1, 0]
    assert not scan["token_labels"]["SYN"][3].any()
    assert scan["scanner"]["pvalue_per_profile_per_strand"] == 1e-4


def test_scanner_matches_brute_force_with_asymmetric_background():
    import MOODS.tools

    bg = np.array([.4, .1, .2, .3])
    rng = np.random.default_rng(23)
    seqs = np.eye(4, dtype=np.uint8)[rng.integers(0, 4, (3, 1344))]
    seqs[0, 400:405] = 0
    profile = matrix()
    scan = M.scan_sequences(seqs, {"SYN": [profile]}, bg)
    expected = np.zeros((3, 28), bool)
    region = np.zeros(3, bool)
    pfm = np.array([profile["pfm"][b] for b in "ACGT"], dtype=float)
    intervals = M.token_intervals()
    for counts in [pfm, pfm[::-1, ::-1]]:
        pwm = np.log((counts + .01 * bg[:, None]) / (counts.sum(0) + .01) / bg[:, None])
        threshold = MOODS.tools.threshold_from_p(pwm.tolist(), bg.tolist(), 1e-4)
        for r, seq in enumerate(seqs):
            for start in range(1344 - 8 + 1):
                window = seq[start:start + 8]
                if window.any(1).all() and (pwm * window.T).sum() >= threshold:
                    region[r] = True
                    expected[r] |= (intervals[:, 0] <= start) & (start + 8 <= intervals[:, 1])
    np.testing.assert_array_equal(scan["region_labels"]["SYN"], region)
    np.testing.assert_array_equal(scan["token_labels"]["SYN"], expected)


def test_background_counts_windows_independently_and_ignores_unknowns(tmp_path):
    seqs = np.stack([encoded("ACGTNN"), encoded("AACGTTNN")])
    expected = np.array([3, 2, 2, 3]) / 10
    np.testing.assert_array_equal(M.sequence_background(seqs, chunk_size=1), expected)
    with h5py.File(tmp_path / "seqs.h5", "w") as f:
        ds = f.create_dataset("onehot", data=seqs)
        np.testing.assert_array_equal(M.sequence_background(ds, chunk_size=2), expected)
    with pytest.raises(ValueError, match="observed base"):
        M.sequence_background(np.zeros((1, 1344, 4), np.uint8))


def test_gc_covariates_and_edges_do_not_treat_unknowns_as_at():
    seqs = np.stack([encoded("ACGT"), encoded("N")])
    scan = M.scan_sequences(seqs, {"SYN": [matrix()]}, [.25] * 4)
    assert scan["region_gc"][0] == .5 and np.isnan(scan["region_gc"][1])
    assert scan["token_gc"][0, 0] == .5 and np.isnan(scan["token_gc"][0, -1])
    assert scan["region_gc_bins"].tolist() == [10, -1]
    np.testing.assert_array_equal(M.gc_bins([0, .05, .3, .95, 1, np.nan]), [0, 1, 6, 19, 19, -1])
    assert scan["edge_class"].tolist() == [0] * 3 + [1] * 22 + [2] * 3
    assert scan["token_lengths"].tolist() == [145, 193, 241] + [244] * 22 + [243, 195, 147]


@pytest.mark.parametrize("bad", [np.full((1, 1344, 4), .25), np.ones((1, 1344, 4)),
                                 np.zeros((1, 1343, 4)), np.full((1, 1344, 4), np.nan)])
def test_invalid_sequences_rejected_before_scanner(bad):
    with pytest.raises(ValueError, match="sequences"):
        M.scan_sequences(bad, {"SYN": [matrix()]}, [.25] * 4)


def fixture_manifest(tmp_path, *, profile=None, status="included"):
    profile = matrix() if profile is None else profile
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps(profile))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"schema_version": 1, "files": {"matrix.json": digest},
                "matrices": {"SYN": [{"id": profile["matrix_id"], "path": "matrix.json",
                                      "sha256": digest, "status": status}]}}
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(manifest))
    return p, path


def test_loader_checks_hashes_and_explicit_heterodimer_exclusion(tmp_path):
    p, file = fixture_manifest(tmp_path)
    assert M.load_matrix_map(p, root=tmp_path)["SYN"][0]["matrix_id"] == "MA0000.1"
    file.write_text(file.read_text() + " ")
    with pytest.raises(ValueError, match="hash mismatch"):
        M.load_matrix_map(p, root=tmp_path)
    p, _ = fixture_manifest(tmp_path, profile=matrix(name="SYN::PARTNER"), status="excluded")
    assert M.load_matrix_map(p, root=tmp_path) == {"SYN": []}
    with pytest.raises(ValueError, match="available matrix"):
        M.scan_sequences(np.stack([encoded("ACGT")]), M.load_matrix_map(p, root=tmp_path), [.25] * 4)
    p, _ = fixture_manifest(tmp_path, profile=matrix(name="SYN::PARTNER"))
    with pytest.raises(ValueError, match="heterodimer"):
        M.load_matrix_map(p, root=tmp_path)


@pytest.mark.parametrize("change", ["name", "species", "identity", "negative", "zero", "status"])
def test_loader_rejects_wrong_scientific_identity_even_with_valid_hash(tmp_path, change):
    profile = matrix()
    if change == "name":
        profile["name"] = "OTHER"
    elif change == "species":
        profile["species"] = [{"tax_id": 10090}]
    elif change == "negative":
        profile["pfm"]["A"][0] = -1
    elif change == "zero":
        profile["pfm"]["A"][0] = 0
    p, _ = fixture_manifest(tmp_path, profile=profile, status="typo" if change == "status" else "included")
    if change == "identity":
        m = json.loads(p.read_text())
        m["matrices"]["SYN"][0]["id"] = "MA0000.2"
        p.write_text(json.dumps(m))
    with pytest.raises(ValueError):
        M.load_matrix_map(p, root=tmp_path)


def test_similarity_detects_shift_and_reverse_complement_and_rejects_uniform():
    a = matrix("ACGTAACG")
    b = matrix("TTTCGTTACGTGG")  # Reverse complement of a at offset3.
    out = M.motif_similarity(a, b)
    assert out["pearson"] == pytest.approx(1)
    assert out["strand"] == "-" and out["overlap"] >= 7
    uniform = {"pfm": np.ones((4, 8))}
    with pytest.raises(ValueError, match="uniform"):
        M.motif_similarity(uniform, a)


def test_pinned_real_inputs_are_hash_valid_human_and_heterodimer_excluded():
    path = Path(__file__).resolve().parents[1] / "results/interpretability/inputs/manifest.json"
    data = json.loads(path.read_text())
    loaded = M.load_matrix_map(path)
    assert [m["matrix_id"] for m in loaded["TBX21"]] == ["MA0690.3"]
    assert "DDIT3" in data["groups"]["CEBPA"]
    assert "SPIC" in data["groups"]["SPI1"]
    # Every retained real profile must survive threshold construction and scan.
    scan = M.scan_sequences(np.stack([encoded("ACGT" * 336)]), loaded, [.25] * 4)
    assert set(scan["region_labels"]) == set(loaded)


def test_control_choice_reproduces_prespecified_sequence_only_screen():
    path = Path(__file__).resolve().parents[1] / "results/interpretability/inputs/manifest.json"
    data = json.loads(path.read_text())
    loaded = M.load_matrix_map(path)
    validation = data["control_validation"]
    assert validation["status"] == "pass" and not validation["outcomes_used"]
    assert data["negative_control"] == "REST" and data["groups"]["REST"] == ["REST"]
    assert "not a TFClass family" in data["group_definitions"]["REST"]["purpose"]
    expected = []
    for check in validation["checks"]:
        candidate = check["candidate"]
        targets = sorted(set(sum([data["groups"][tf] for tf in data["focal_tfs"][:4]], [])) & set(loaded))
        maximum = max(M.motif_similarity(a, b)["pearson"] for tf in targets for a in loaded[tf] for b in loaded[candidate])
        assert maximum == pytest.approx(check["worst_pair"]["pearson"], abs=1e-12)
        passed = maximum < validation["maximum_allowed_pearson_exclusive"]
        assert check["status"] == ("pass" if passed else "fail")
        if passed and check["all_three_folds_trained"]:
            assert min(check["training_member_detection_by_fold"]) >= .01
            expected.append(candidate)
    assert expected[0] == "REST"


def test_fixed_background_scan_is_invariant_to_region_batching():
    seqs = np.stack([encoded("N" * 137 + "ACGTAACG"), encoded("N" * 300 + "CGTTACGT")])
    matrix_map = {"SYN": [matrix()]}
    whole = M.scan_sequences(seqs, matrix_map, [.25] * 4)
    pieces = [M.scan_sequences(x[None], matrix_map, [.25] * 4) for x in seqs]
    for key in ["region_labels", "token_labels"]:
        np.testing.assert_array_equal(whole[key]["SYN"], np.concatenate([p[key]["SYN"] for p in pieces]))
    assert all(p["scanner"] == whole["scanner"] for p in pieces)
