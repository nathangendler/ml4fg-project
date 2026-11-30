"""Frozen, sequence/identity-selected interpretation scopes, separate from prediction scoring."""

import hashlib
import subprocess
from datetime import datetime, timezone

import numpy as np

from ml4fg import final_eval as F
from ml4fg.folds import load_fold

ROOT = F.ROOT
INPUTS = "results/interpretability/inputs/manifest.json"
FOCALS = ["SPI1", "CEBPA", "PAX5", "TBX21"]
PARAMETERS = {
    "random_controls": 32,
    "random_seed": 0,
    "bootstrap_replicates": 1000,
    "bootstrap_seed": 0,
    "gc_bin_width": 0.05,
    "matching_seed": 0,
    "motif_pvalue": 1e-4,
    "pseudocount": 0.01,
    "strands": "both",
    "motif_N_policy": "exclude hits overlapping N",
    "background": "A/C/G/T frequencies over all retained 1344-bp model windows, ignoring N; overlaps counted per window",
    "token_hit_rule": "entire hit inside clipped nominal stem field",
    "attention_aggregation": "sum included member TF keys, uniform mean over heads/layers, then equal metacell mean",
    "uncertainty": "paired whole-metacell and whole-region occurrence bootstrap, rematch each replicate",
}


def sources():
    paths = sorted((ROOT / "src/ml4fg/interpretation").glob("*.py"))
    paths += [
        ROOT / "pyproject.toml",
        ROOT / "scripts/interpretability.py",
        ROOT / "scripts/modal_interpret.py",
        ROOT / "scripts/interpret_dispatch.py",
        ROOT / "env/interpretability-requirements.txt",
    ]
    return F.source_fingerprints() | {F.relative(p): F.sha256(p) for p in paths}


def selected_indices(ids, eligible, limit):
    """Choose by stable identifier hash, then retain original source order."""
    indices = np.flatnonzero(eligible)
    ordered = sorted(
        indices,
        key=lambda i: (hashlib.sha256(str(ids[i]).encode()).hexdigest(), str(ids[i])),
    )
    return np.array(sorted(ordered[:limit]), dtype=np.int64)


def verify_files(files):
    for relative, digest in files.items():
        path = F.resolve(relative)
        if not path.is_file() or F.sha256(path) != digest:
            raise ValueError(f"Input identity mismatch: {relative}")


def verify_data_files(files):
    # Interpretation uses sequence, RNA/TF and split identities, never raw ATAC targets.
    verify_files(
        {
            path: digest
            for path, digest in files.items()
            if path != "data/processed/pbmc/atac.h5ad"
        }
    )


def prepare(
    selection_path, analysis_id, *, grid="test", n_regions=256, unit_limit=None
):
    """Freeze every available selected main_reg seed-zero run; no outcome-based choices."""
    if not analysis_id or any(
        c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in analysis_id
    ):
        raise ValueError(
            "Analysis ID must use lowercase letters, numbers, hyphens or underscores"
        )
    if grid not in ("test", "val") or type(n_regions) is not int or n_regions < 1:
        raise ValueError("Invalid sequence-only grid selection")
    if grid == "test" and unit_limit is not None:
        raise ValueError("Final analysis must retain every test-split metacell")
    if unit_limit is not None and (type(unit_limit) is not int or unit_limit < 1):
        raise ValueError("Validation unit limit must be a positive integer")
    if grid == "test" and n_regions != 256:
        raise ValueError("Final analysis uses the declared 256-region subset")
    selection_path = F.resolve(selection_path)
    selection = F.read_json(selection_path)
    verify_files(selection["source_sha256"])
    inputs = F.read_json(ROOT / INPUTS)
    verify_files(inputs["files"])
    if (
        inputs["focal_tfs"] != FOCALS + [inputs["negative_control"]]
        or inputs["negative_control"] in FOCALS
        or inputs["control_validation"]["status"] != "pass"
    ):
        raise ValueError(
            "Required focal TFs and sequence-validated negative control differ"
        )
    runs = [r for r in selection["runs"] if r["model"] == "main_reg" and r["seed"] == 0]
    if not runs or len({r["fold"] for r in runs}) != len(runs):
        raise ValueError(
            "Need one validation-selected main_reg seed-zero checkpoint per available fold"
        )
    if grid == "test" and (
        {run["fold"] for run in runs} != {1, 2, 3}
        or not selection.get("selected_complete")
    ):
        raise ValueError(
            "Final interpretation requires the completed three-fold selection"
        )
    entries = []
    for run in runs:
        fold = load_fold(run["fold"], sequences=False)
        mc, regions = fold["metacells"], fold["regions"]
        data = selection["data"][str(run["fold"])]
        verify_data_files(data["files"])
        if F.fold_identity(fold, run["fold"]) != data["identity"]:
            raise ValueError("Selection data identity differs from restored PBMC fold")
        verify_files(
            {
                run["checkpoint_path"]: run["checkpoint_sha256"],
                run["report_path"]: run["report_sha256"],
            }
        )
        cols = selected_indices(
            regions.peak.to_numpy(), regions.split.to_numpy() == grid, n_regions
        )
        units = np.flatnonzero(mc.obs.split.to_numpy() == grid)
        if unit_limit is not None:
            units = selected_indices(
                mc.obs_names.to_numpy(), mc.obs.split.to_numpy() == grid, unit_limit
            )
        if not len(cols) or not len(units):
            raise ValueError("Empty interpretation grid")
        entries.append(
            {
                "run": run,
                "unit_indices": units.tolist(),
                "unit_ids": mc.obs_names[units].astype(str).tolist(),
                "region_indices": cols.tolist(),
                "region_ids": regions.peak.iloc[cols].astype(str).tolist(),
                "cell_types": mc.obs.cell_type.iloc[units].astype(str).tolist(),
                "heldout": mc.obs.heldout.iloc[units].astype(bool).tolist(),
                "tfs": list(map(str, mc.uns["tfs"])),
                "untrained_tfs": fold["info"]["untrained_tfs"],
                "data": data,
            }
        )
    spec = {
        "schema_version": 1,
        "analysis_id": analysis_id,
        "status": "frozen",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "prepared_from_git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source_identity_note": "The exact source hashes bind this analysis, including any uncommitted implementation files at freeze time.",
        "selection_path": F.relative(selection_path),
        "selection_sha256": F.sha256(selection_path),
        "selection_snapshot": selection["snapshot"],
        "experiment_id": selection["experiment_id"],
        "inputs_path": INPUTS,
        "inputs_sha256": F.sha256(ROOT / INPUTS),
        "source_sha256": sources(),
        "grid": grid,
        "region_count_requested": n_regions,
        "region_selection": "SHA-256 of peak ID, lexicographic ascending; retain source order; no model outcomes",
        "unit_selection": "all split metacells"
        if unit_limit is None
        else f"validation sanity only: first {unit_limit} by SHA-256 of metacell ID",
        "runs": entries,
        "focal_tfs": inputs["focal_tfs"],
        "negative_control": inputs["negative_control"],
        "groups": inputs["groups"],
        "negative_control_intervention": "singleton only; its one-member entry is not a TFClass family",
        "parameters": PARAMETERS,
        "expected_lineages": {
            "SPI1": ["Classical monocytes", "Non-classical monocytes", "DC2"],
            "CEBPA": ["Classical monocytes", "Non-classical monocytes"],
            "PAX5": ["Age-associated B cells", "Memory B cells", "Naive B cells"],
            "TBX21": [
                "CD16+ NK cells",
                "CD16- NK cells",
                "Tem/Temra cytotoxic T cells",
            ],
            inputs["negative_control"]: [],
        },
        "scope_note": "Focused descriptive model-sensitivity and positional motif-association analysis; one seed per available selected fold. No causal, binding, or population-level claim.",
    }
    path = ROOT / "results/interpretability" / analysis_id / "analysis_spec.json"
    F.write_once(path, spec)
    return path


def validate(path):
    spec = F.read_json(F.resolve(path))
    if spec.get("schema_version") != 1 or spec.get("status") != "frozen":
        raise ValueError("A frozen version-one analysis specification is required")
    if spec["parameters"] != PARAMETERS:
        raise ValueError(
            "Specification parameters differ from the supported frozen analysis"
        )
    verify_files(spec["source_sha256"])
    verify_files(
        {
            spec["selection_path"]: spec["selection_sha256"],
            spec["inputs_path"]: spec["inputs_sha256"],
        }
    )
    inputs = F.read_json(ROOT / spec["inputs_path"])
    verify_files(inputs["files"])
    selection = F.read_json(ROOT / spec["selection_path"])
    folds = [entry["run"]["fold"] for entry in spec["runs"]]
    if not folds or len(folds) != len(set(folds)):
        raise ValueError("Analysis requires nonempty, unique fold coverage")
    if spec["grid"] == "test" and (
        set(folds) != {1, 2, 3}
        or not selection.get("selected_complete")
        or spec["region_count_requested"] != 256
    ):
        raise ValueError(
            "Final analysis requires the completed three-fold, 256-region scope"
        )
    if spec["groups"] != inputs["groups"] or spec["focal_tfs"] != inputs["focal_tfs"]:
        raise ValueError("TF/group definitions differ from frozen inputs")
    for entry in spec["runs"]:
        run = entry["run"]
        if (
            run not in selection["runs"]
            or run["model"] != "main_reg"
            or run["seed"] != 0
        ):
            raise ValueError("Run differs from frozen validation-selected checkpoint")
        verify_data_files(entry["data"]["files"])
        verify_files(
            {
                run["checkpoint_path"]: run["checkpoint_sha256"],
                run["report_path"]: run["report_sha256"],
            }
        )
        fold = load_fold(run["fold"], sequences=False)
        mc, regions = fold["metacells"], fold["regions"]
        if F.fold_identity(fold, run["fold"]) != entry["data"]["identity"]:
            raise ValueError("Data identity differs from frozen specification")
        units = np.array(entry["unit_indices"])
        cols = np.array(entry["region_indices"])
        if (
            mc.obs_names[units].astype(str).tolist() != entry["unit_ids"]
            or regions.peak.iloc[cols].astype(str).tolist() != entry["region_ids"]
            or mc.obs.cell_type.iloc[units].astype(str).tolist() != entry["cell_types"]
            or mc.obs.heldout.iloc[units].astype(bool).tolist() != entry["heldout"]
            or list(map(str, mc.uns["tfs"])) != entry["tfs"]
            or fold["info"]["untrained_tfs"] != entry["untrained_tfs"]
            or not np.all(mc.obs.split.iloc[units] == spec["grid"])
            or not np.all(regions.split.iloc[cols] == spec["grid"])
        ):
            raise ValueError("Frozen unit/region/TF ordering or split mismatch")
        expected_cols = selected_indices(
            regions.peak.to_numpy(),
            regions.split.to_numpy() == spec["grid"],
            spec["region_count_requested"],
        )
        if not np.array_equal(cols, expected_cols):
            raise ValueError(
                "Regions were not selected by the frozen identifier-only rule"
            )
        if spec["grid"] == "test" and not np.array_equal(
            units, np.flatnonzero(mc.obs.split == "test")
        ):
            raise ValueError("Final analysis omits test-split metacells")
    return spec
