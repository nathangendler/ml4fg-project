import copy
import csv
import xml.etree.ElementTree as ET

import pytest

from ml4fg.interpretation import report as R


@pytest.fixture
def table_rows():
    # Deliberately use scientific construction order, not JSON's sorted keys.
    return [
        {
            "tf": "SPI1",
            "estimate": 0.125,
            "ci_low": -0.02,
            "status": "ok",
            "members": ["SPI1", "SPIB"],
            "bootstrap": {"valid": 1000, "undefined": 0},
        },
        {
            "tf": "PAX5",
            "estimate": None,
            "ci_low": None,
            "status": "unavailable",
            "members": [],
            "reason": "untrained focal TF",
        },
    ]


def test_table_regeneration_survives_frozen_json_key_sorting(tmp_path, table_rows):
    original = tmp_path / "knockout.tsv"
    R.write_table(original, table_rows)
    expected = original.read_bytes()
    saved = tmp_path / "statistics.json"
    R.F.write_once(saved, {"rows": {"knockout": table_rows}})
    reloaded = R.F.read_json(saved)["rows"]["knockout"]
    assert list(reloaded[0]) != list(table_rows[0])

    regenerated = tmp_path / "regenerated.tsv"
    R.write_table(regenerated, reloaded)
    assert regenerated.read_bytes() == expected
    R.write_table(original, reloaded)
    assert original.read_bytes() == expected
    with original.open(newline="") as stream:
        recovered = list(csv.DictReader(stream, delimiter="\t"))
    assert recovered[0]["estimate"] == "0.125"
    assert recovered[1]["estimate"] == ""
    assert recovered[1]["reason"] == "untrained focal TF"


def test_table_regeneration_rejects_changed_numeric_result(tmp_path, table_rows):
    path = tmp_path / "knockout.tsv"
    R.write_table(path, table_rows)
    expected = path.read_bytes()
    changed = copy.deepcopy(table_rows)
    changed[0]["estimate"] = -0.125
    with pytest.raises(ValueError, match="conflicting regenerated table"):
        R.write_table(path, changed)
    assert path.read_bytes() == expected


@pytest.fixture
def report_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(R.F, "ROOT", tmp_path)
    spec = {
        "analysis_id": "validation-render-test",
        "grid": "val",
        "selection_sha256": "0" * 64,
        "focal_tfs": ["SPI1", "REST"],
        "negative_control": "REST",
        "runs": [{"run": {"fold": 1, "seed": 0}, "unit_ids": ["u1"],
                  "region_ids": ["r1", "r2"]}],
        "parameters": {"bootstrap_replicates": 1000},
    }
    common = {"fold": 1, "cell_type": "B cells"}
    unavailable = dict(common, tf="REST", intervention="singleton", estimate=None,
                       ci_low=None, ci_high=None, status="unavailable")
    rows = {
        "knockout": [dict(common, tf="SPI1", intervention="group", estimate=0.03,
                          ci_low=0.01, ci_high=0.05), unavailable],
        "attention": [dict(common, tf="SPI1", intervention="group", estimate=0.6,
                           ci_low=0.45, ci_high=0.7), unavailable],
        "eligibility": [{"tf": "REST", "intervention": "singleton", "status": "ok"}],
    }
    return spec, rows


def test_figures_render_estimates_and_unavailable_control(tmp_path, report_fixture):
    spec, rows = report_fixture
    paths = [tmp_path / path for path in R.figures(spec, rows, tmp_path / "figures")]
    assert {path.name for path in paths} == {
        "knockout.png", "knockout.svg", "attention.png", "attention.svg"
    }
    for path in paths:
        if path.suffix == ".png":
            assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        else:
            assert ET.parse(path).getroot().tag == "{http://www.w3.org/2000/svg}svg"


def test_complete_report_regenerates_identically_without_collecting_rows(
    tmp_path, monkeypatch, report_fixture
):
    spec, rows = report_fixture
    destination = tmp_path / "results" / spec["analysis_id"]
    spec_path = destination / "analysis_spec.json"
    R.F.write_once(spec_path, spec)
    receipts = [{"path": "data/fixture/fold1.json", "sha256": "1" * 64}]
    monkeypatch.setattr(R.S, "validate", lambda path: spec)
    monkeypatch.setattr(R.W, "collect_rows", lambda path: (spec, rows, receipts))

    summary_path = R.report(spec_path)
    expected = {path.name: path.read_bytes() for path in destination.iterdir()}
    assert {"statistics.json", "summary.json", "README.md", "knockout.tsv",
            "attention.tsv", "eligibility.tsv"} <= expected.keys()
    reloaded = R.F.read_json(destination / "statistics.json")["rows"]
    assert list(reloaded) != list(rows)

    def must_not_recompute(path):
        pytest.fail("Table-based regeneration must not collect rows or recompute statistics")

    monkeypatch.setattr(R.W, "collect_rows", must_not_recompute)
    assert R.report(spec_path, from_tables=True) == summary_path
    assert {path.name: path.read_bytes() for path in destination.iterdir()} == expected
