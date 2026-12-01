"""Render completed three-fold replication JSON without scoring or inference.

The finalization index is the publication gate. Outputs are confined to the new
replication figure directory; identical reruns are allowed, conflicting files
are refused. No training reports, predictions, or processed data are opened.
"""
import argparse
import hashlib
import io
import json
import math
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = "replication-2026-11-30"
MODELS = {"main_reg": "Cross-attention", "adaln_reg": "adaLN", "xchrom_tf": "TF-input XChrom"}
GRID = "test_metacells_x_chr8_chr9"
PAIRS = {(fold, "main_reg", other) for fold in (1, 2, 3) for other in ("adaln_reg", "xchrom_tf")}
PARAMETERS = {"n_boot": 10000, "bootstrap_seed": 0, "assignment_seeds": list(range(20)),
              "n_select": 2000, "seed_averaging": "mean sigmoid probabilities",
              "interval": "paired 95% percentile", "comparisons_adjusted_for_multiplicity": False}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def key(run):
    return f"fold{run['fold']}/{run['model']}/seed{run['seed']}"


def finite(value, bound=None):
    return (type(value) in (int, float) and math.isfinite(value)
            and (bound is None or abs(value) <= bound))


def load_bundle(selection_path):
    """Verify the complete JSON provenance chain before allowing any output."""
    selection_path = Path(selection_path).resolve()
    directory = ROOT / "results/final/experiments/pbmc-replication/snapshots" / SNAPSHOT
    require(selection_path == directory / "model_selection.json", "Pass the fixed replication snapshot selection")
    inputs = {}

    def read(path, expected=None):
        path = Path(path).resolve()
        require(path.is_relative_to(ROOT) and path.suffix == ".json" and path.is_file(),
                f"Required completed JSON artifact is missing or outside the project: {path}")
        digest = sha256(path)
        require(expected is None or digest == expected, f"Artifact hash mismatch: {path}")
        inputs[str(path.relative_to(ROOT))] = digest
        return json.loads(path.read_text())

    def artifact(name, expected_path):
        entry = index["artifacts"][name]
        require(entry["path"] == str(expected_path.relative_to(ROOT)), f"Unexpected {name} path")
        return read(expected_path, entry["sha256"])

    index = read(directory / "finalization-index.json")
    selection = read(selection_path, index["selection_sha256"])
    runs = selection["runs"]
    expected_runs = {f"fold{fold}/{model}/seed0" for fold in (1, 2, 3) for model in MODELS}
    require(selection["schema_version"] == 1 and selection["experiment_id"] == "pbmc-replication"
            and selection["snapshot"] == SNAPSHOT and len(runs) == 9 and {key(r) for r in runs} == expected_runs
            and selection["selected_complete"] is True and selection["reference_complete"] is False
            and selection["descriptive_only"] is True and selection["full_study_claim"] is None
            and selection["protocol"]["status"] == "frozen", "Selection is not the complete descriptive seed-0 tier")
    protocol_digest = hashlib.sha256(json.dumps(selection["protocol"], sort_keys=True, allow_nan=False).encode()).hexdigest()
    require(protocol_digest == selection["protocol_content_sha256"], "Embedded protocol hash mismatch")
    by_key = {key(run): run for run in runs}
    jobs = index["inference_jobs"]
    expected_jobs = expected_runs - {f"fold1/{model}/seed0" for model in MODELS}
    require(index["schema_version"] == 1 and len(jobs) == 6 and {job["run"] for job in jobs} == expected_jobs
            and all(job["status"] == "complete" for job in jobs), "Finalization is missing completed inference receipts")
    for job in jobs:
        run = by_key[job["run"]]
        require(job["selection_sha256"] == index["selection_sha256"]
                and job["checkpoint_sha256"] == run["checkpoint_sha256"]
                and job["data_identity"] == run["data_identity"], "Finalization receipt identity mismatch")
    require(len(index["volumes"]) == 2
            and {v["name"] for v in index["volumes"]} == {"ml4fg-final-evaluation", "ml4fg-pbmc-replication"}
            and all(v["cleanup_status"] == "deleted" for v in index["volumes"]), "Finalization cleanup is incomplete")
    reproduction = index["saved_predictions_reproduction"]
    require(reproduction["status"] == "pass" and reproduction["inference_performed"] is False
            and reproduction["hashes_before"] == reproduction["hashes_after"], "Comparison regeneration is incomplete")

    comparison_path = directory / "uncertainty/primary_comparisons.json"
    comparisons = artifact("comparisons", comparison_path)
    require(reproduction["hashes_after"].get(str(comparison_path.relative_to(ROOT))) == sha256(comparison_path),
            "Comparisons differ from the verified regeneration")
    rows = comparisons["rows"]
    require(comparisons["schema_version"] == 1 and comparisons["experiment_id"] == selection["experiment_id"]
            and comparisons["snapshot"] == SNAPSHOT and comparisons["selection_sha256"] == sha256(selection_path)
            and comparisons["protocol_sha256"] == selection["protocol_sha256"]
            and comparisons["frozen_source_sha256"] == selection["source_sha256"]
            and comparisons["selected_complete"] is True and comparisons["reference_complete"] is False
            and comparisons["descriptive_only"] is True and comparisons["diagnostic"] is False
            and comparisons["grid"] == GRID and comparisons["parameters"] == PARAMETERS
            and not comparisons["missing"] and len(rows) == 6
            and {(r["fold"], r["model_a"], r["model_b"]) for r in rows} == PAIRS
            and set(comparisons["overall_claim"]) == {f"main_reg_minus_{m}" for m in ("adaln_reg", "xchrom_tf")}
            and all(v is None for v in comparisons["overall_claim"].values()),
            "Comparisons are missing, diagnostic, or incompatible with the six descriptive rows")
    lineages = {fold: selection["data"][str(fold)]["identity"]["heldout_lineage"] for fold in (1, 2, 3)}
    for run in runs:
        require(run["data_identity"] == selection["data"][str(run["fold"])]["identity"]
                and finite(run["training_loop_hours"]) and run["training_loop_hours"] > 0
                and run["stopped_by"] in {"budget", "patience", "backstop"}, "Training identity or stop metadata is incomplete")
    for row in rows:
        bootstrap, delta = row["bootstrap"], row["bootstrap"]["diff"]
        require(row["heldout_lineage"] == lineages[row["fold"]] and row["included_seeds"] == [0]
                and row["descriptive_only"] is True and row["fold_win"] is None
                and bootstrap["n_boot"] == 10000 and bootstrap["seed"] == 0
                and type(bootstrap["n_undefined"]) is int and 0 <= bootstrap["n_undefined"] <= 10000
                and row["status"] in {"available", "undefined"}, "Comparison row identity or bootstrap coverage mismatch")
        require(all(delta[k] is None or finite(delta[k], 2) for k in ("estimate", "lo", "hi")), "Invalid paired difference")
        require(row["status"] != "available" or all(finite(delta[k], 2) for k in ("estimate", "lo", "hi")),
                "Available comparison lacks its estimate or interval")
        require(delta["lo"] is None or delta["hi"] is None or delta["lo"] <= delta["hi"], "Reversed confidence interval")

    reference = artifact("fold1_evaluation_reference", directory / "pbmc/fold1/evaluation-reference.json")
    old_path = ROOT / reference["source_selection_path"]
    old = read(old_path, reference["source_selection_sha256"])
    require(reference["source_selection_sha256"] == selection["protocol"]["previous_snapshot_sha256"],
            "Fold-one reference points to a different original selection")
    old_runs = {key(run): run for run in old["runs"]}
    for run in runs:
        if run["fold"] == 1:
            require(key(run) in old_runs and all(run[field] == old_runs[key(run)][field] for field in
                    ("checkpoint_sha256", "report_sha256", "data_identity", "config", "selected")),
                    "Reused fold-one model identity changed")
    require(all(old["data"]["1"][field] == selection["data"]["1"][field] for field in ("identity", "files")),
            "Reused fold-one data identity changed")
    evaluations = {1: read(ROOT / reference["evaluation_path"], reference["evaluation_sha256"])}
    for fold in (2, 3):
        evaluations[fold] = artifact(f"fold{fold}_evaluation", directory / f"pbmc/fold{fold}/evaluation.json")
    pearson, counts = {}, {}
    for fold, evaluation in evaluations.items():
        evaluated_selection = old if fold == 1 else selection
        evaluated_hash = reference["source_selection_sha256"] if fold == 1 else sha256(selection_path)
        require(evaluation["schema_version"] == 1 and evaluation["fold"] == fold
                and evaluation["heldout_lineage"] == lineages[fold] and evaluation["selection_sha256"] == evaluated_hash
                and evaluation["protocol_sha256"] == evaluated_selection["protocol_sha256"]
                and evaluation["selected_complete"] is True and evaluation["descriptive_only"] is True
                and set(evaluation["models"]) == {f"{model}_s0" for model in MODELS}, "Evaluation identity mismatch")
        pearson[fold], counts[fold] = [], None
        for model in MODELS:
            strata = evaluation["models"][f"{model}_s0"]["grids"][GRID]["strata"]
            values, n_units = [], []
            for name in ("seen", "heldout"):
                value = strata[name]["metrics"]["all"]["pearson_mean"]
                require(strata[name]["status"] == "available" and (value is None or finite(value, 1)),
                        "Within-lineage Pearson stratum is incomplete or invalid")
                values.append(value)
                n_units.append(strata[name]["n_units"])
            require(counts[fold] is None or counts[fold] == n_units, "Models use different stratum sizes")
            counts[fold] = n_units
            pearson[fold].append(values)
    return {"selection": selection, "rows": sorted(rows, key=lambda r: (r["fold"], r["model_b"])),
            "lineages": lineages, "pearson": pearson, "counts": counts, "inputs": inputs}


def draw(bundle):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "svg.hashsalt": SNAPSHOT}):
        fig = plt.figure(figsize=(14, 10.5))
        fig.text(.05, .965, "PBMC generalization across three folds", fontsize=19, weight="bold")
        fig.text(.05, .93, "Training seed 0 only · Descriptive, conditional 95% intervals · Pairwise comparisons are unadjusted",
                 fontsize=11, color="#444444")
        ax = fig.add_axes([.27, .555, .46, .315])
        ax.set_title("A  Paired differences in cross-fitted lineage-contrast Pearson on chr8/chr9", loc="left", fontsize=11, pad=12)
        positions = [7, 6, 4, 3, 1, 0]
        labels, limits = [], [0.0]
        colors = {"adaln_reg": "#287a8e", "xchrom_tf": "#b65c39"}
        for y, row in zip(positions, bundle["rows"]):
            delta = row["bootstrap"]["diff"]
            labels.append(f"Fold {row['fold']} · {row['heldout_lineage']}\nvs {MODELS[row['model_b']]}")
            color = colors[row["model_b"]]
            if delta["lo"] is not None and delta["hi"] is not None:
                ax.hlines(y, delta["lo"], delta["hi"], color=color, linewidth=2)
                ax.vlines([delta["lo"], delta["hi"]], y-.1, y+.1, color=color, linewidth=1)
                limits.extend([delta["lo"], delta["hi"]])
            if delta["estimate"] is not None:
                ax.plot(delta["estimate"], y, "o", color=color, markersize=6)
                limits.append(delta["estimate"])
            values = ["NA" if delta[k] is None else f"{delta[k]:+.3f}" for k in ("estimate", "lo", "hi")]
            text = f"{values[0]} [{values[1]}, {values[2]}]  u={row['bootstrap']['n_undefined']}"
            ax.text(1.03, y, text, transform=ax.get_yaxis_transform(), va="center", fontsize=9)
        span = max(max(limits)-min(limits), .1)
        ax.set_xlim(min(limits)-.08*span, max(limits)+.08*span)
        ax.set_ylim(-.65, 7.65)
        ax.set_yticks(positions, labels, fontsize=10)
        ax.axvline(0, color="#777777", linewidth=.8, linestyle="--")
        ax.set_xlabel("Cross-attention − comparator (Pearson difference)", fontsize=10)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=12)
        fig.text(.05, .49, "A contrasts held-out versus seen lineage means; positive paired differences favor cross-attention.\n"
                 "u = undefined / 10,000 paired replicates; NA = undefined estimate or interval.",
                 fontsize=9, color="#444444")
        fig.text(.05, .465, "B  Mean per-region Pearson within seen and held-out test metacells · chr8/chr9", fontsize=12, weight="bold")
        cmap = plt.get_cmap("RdBu").with_extremes(bad="#e7e7e7")
        for fold, x in zip((1, 2, 3), (.18, .46, .74)):
            heat = fig.add_axes([x, .26, .14, .16])
            values = np.array(bundle["pearson"][fold], dtype=float)
            im = heat.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
            heat.set_title(f"Fold {fold}\nHeld out: {bundle['lineages'][fold]}", fontsize=10, pad=9)
            heat.set_xticks([0, 1], [f"Seen\nn={bundle['counts'][fold][0]}", f"Held out\nn={bundle['counts'][fold][1]}"], fontsize=9)
            heat.set_yticks(range(3), list(MODELS.values()), fontsize=9)
            heat.tick_params(length=0)
            heat.spines[:].set_visible(False)
            for row in range(3):
                for col in range(2):
                    value = values[row, col]
                    heat.text(col, row, "NA" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center",
                              fontsize=11, color="white" if np.isfinite(value) and abs(value) > .6 else "#222222")
        bar = fig.colorbar(im, cax=fig.add_axes([.925, .26, .012, .16]), ticks=[-1, 0, 1])
        bar.set_label("Pearson r", fontsize=9)
        fig.text(.05, .205, "B measures variation across metacells separately within each stratum, averaged over evaluable regions; no intervals are shown.", fontsize=9)
        fig.text(.05, .17, "Training-loop hours / stop reason", fontsize=10, weight="bold")
        by_key = {key(run): run for run in bundle["selection"]["runs"]}
        for fold, x in zip((1, 2, 3), (.40, .61, .82)):
            fig.text(x, .17, f"Fold {fold}", ha="center", fontsize=10, weight="bold")
            for y, model in zip((.14, .117, .094), MODELS):
                run = by_key[f"fold{fold}/{model}/seed0"]
                fig.text(x, y, f"{run['training_loop_hours']:.3f} h · {run['stopped_by']}", ha="center", fontsize=9)
        for y, model in zip((.14, .117, .094), MODELS):
            fig.text(.05, y, MODELS[model], fontsize=9)
        fig.text(.05, .042, "Budget stops are censored; unequal training durations limit comparisons across models and folds.\n"
                 "Intervals resample metacells and regions conditional on fitted seed-0 models; they do not establish training-seed robustness.",
                 fontsize=9, color="#444444", linespacing=1.5)
        outputs = {}
        for extension in ("png", "svg"):
            stream = io.BytesIO()
            metadata = {"Date": None, "Creator": "ml4fg replication figure renderer"} if extension == "svg" else {"Software": "ml4fg replication figure renderer"}
            fig.savefig(stream, format=extension, dpi=180, metadata=metadata)
            outputs[f"pbmc_three_fold_test.{extension}"] = stream.getvalue()
        plt.close(fig)
    return outputs, {"python": platform.python_version(), "matplotlib": matplotlib.__version__, "numpy": np.__version__}


def render(selection_path):
    bundle = load_bundle(selection_path)
    outputs, versions = draw(bundle)
    provenance = {"schema_version": 1, "snapshot": SNAPSHOT, "renderer_source_sha256": sha256(__file__),
                  "input_sha256": bundle["inputs"], "runtime": versions, "statistics_recomputed": False,
                  "inference_performed": False, "training_seeds": [0], "heldout_lineages": bundle["lineages"],
                  "interval_scope": "Descriptive paired 95% percentile intervals conditional on fitted seed-0 models; no seed robustness or multiplicity-adjusted claim.",
                  "figure_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in outputs.items()}}
    outputs["provenance.json"] = (json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
    destination = ROOT / "figures/final" / SNAPSHOT
    for name, data in outputs.items():
        target = destination / name
        require(not target.exists() or target.read_bytes() == data, f"Refusing to replace a conflicting figure artifact: {target}")
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in outputs.items():
        target = destination / name
        if not target.exists():
            with target.open("xb") as stream:
                stream.write(data)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True)
    args = parser.parse_args(argv)
    try:
        print(render(args.selection))
        return 0
    except (ValueError, KeyError, OSError, TypeError, json.JSONDecodeError) as error:
        print(f"Replication figure refused: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
