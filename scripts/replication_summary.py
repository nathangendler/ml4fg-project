"""Summarize collected replication artifacts without training, inference or scoring."""
import argparse
import math
import os
from pathlib import Path

from ml4fg import final_budget as B, final_eval as F

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "results/final/experiments/pbmc-final/snapshots/evaluation-2026-11-29"
MODELS = {"main_reg": "Cross-attention", "adaln_reg": "adaLN", "xchrom_tf": "TF-input XChrom"}
PAIRS = {(f, "main_reg", other) for f in (1, 2, 3) for other in ("adaln_reg", "xchrom_tf")}


def number(value):
    return f"{value:.6f}" if isinstance(value, (int, float)) and math.isfinite(value) else "unavailable"


def summarize(selection_path):
    selection_path = Path(selection_path).resolve()
    directory = selection_path.parent
    selection = F.read_json(selection_path)
    expected = {f"fold{fold}/{model}/seed0" for fold in (1, 2, 3) for model in MODELS}
    if (selection["experiment_id"] != "pbmc-replication" or len(selection["runs"]) != 9
            or {F.run_key(run) for run in selection["runs"]} != expected
            or not selection["selected_complete"] or selection["reference_complete"]
            or not selection["descriptive_only"]):
        raise ValueError("Summary requires the completed reduced nine-run tier")
    comparison_path = directory / "uncertainty/primary_comparisons.json"
    comparisons = F.read_json(comparison_path)
    rows = comparisons["rows"]
    parameters = {"n_boot": 10000, "bootstrap_seed": 0, "assignment_seeds": list(range(20)),
                  "n_select": 2000, "seed_averaging": "mean sigmoid probabilities",
                  "interval": "paired 95% percentile", "comparisons_adjusted_for_multiplicity": False}
    if (comparisons["selection_sha256"] != F.sha256(selection_path)
            or comparisons["protocol_sha256"] != selection["protocol_sha256"]
            or len(rows) != 6 or {(r["fold"], r["model_a"], r["model_b"]) for r in rows} != PAIRS
            or not comparisons["selected_complete"] or not comparisons["descriptive_only"]
            or any(value is not None for value in comparisons["overall_claim"].values())
            or comparisons["parameters"] != parameters or comparisons["diagnostic"]
            or comparisons["grid"] != "test_metacells_x_chr8_chr9"
            or any(r["included_seeds"] != [0] or r["fold_win"] is not None
                   or r["bootstrap"]["n_boot"] != 10000 or r["bootstrap"]["seed"] != 0 for r in rows)):
        raise ValueError("Comparison identity, coverage or claim differs from the reduced tier")
    original = F.read_json(ORIGINAL / "model_selection.json")
    previous_runs = {F.run_key(run): run for run in original["runs"]}
    for run in selection["runs"]:
        if run["fold"] == 1:
            old = previous_runs[F.run_key(run)]
            if any(old[field] != run[field] for field in ("checkpoint_sha256", "report_sha256", "data_identity", "config", "selected")):
                raise ValueError("Fold-one evidence belongs to different selected models or data")
    if any(original["data"]["1"][field] != selection["data"]["1"][field] for field in ("identity", "files")):
        raise ValueError("Fold-one evidence uses different processed data")
    evidence = {"summary_source_sha256": F.sha256(Path(__file__)), "selection_sha256": F.sha256(selection_path),
                "comparison_sha256": F.sha256(comparison_path), "evaluations": {}, "reports": {}}
    for fold in (1, 2, 3):
        evaluation = (ORIGINAL if fold == 1 else directory) / f"pbmc/fold{fold}/evaluation.json"
        evaluated_selection = ORIGINAL / "model_selection.json" if fold == 1 else selection_path
        result = F.read_json(evaluation)
        if (result["fold"] != fold or result["selection_sha256"] != F.sha256(evaluated_selection)
                or set(result["models"]) != {f"{name}_s0" for name in MODELS}):
            raise ValueError("Collected evaluation has a different identity or model inventory")
        evidence["evaluations"][str(fold)] = {"path": os.path.relpath(evaluation, directory),
                                               "sha256": F.sha256(evaluation), "reused": fold == 1}
    for run in selection["runs"]:
        if F.sha256(ROOT / run["report_path"]) != run["report_sha256"]:
            raise ValueError("Selected training report changed")
        evidence["reports"][F.run_key(run)] = run["report_sha256"]
    cost_path = directory / "cost_at_completion.json"
    ledger = F.read_json(cost_path if cost_path.exists() else ROOT / "results/phase7/modal_usage.json")
    cost = B.accounting(ledger)
    if cost["running_workers"] or cost["accounted_usd"] + cost["future_inference_reserve_usd"] > 27 + 1e-9:
        raise ValueError("Cost snapshot requires closed paid jobs and protected budget headroom")
    F.write_once(cost_path, ledger)
    evidence["cost_snapshot_sha256"] = F.sha256(cost_path)
    F.write_once(directory / "summary_provenance.json", evidence)
    lines = ["# PBMC replication results", "",
             "The selected tier contains **9 of 27 reference runs**: three models across all three PBMC folds, with training seed 0 only. The three original fold-1 predictions were reused; only the six new models required inference. Eighteen additional-seed runs remain deferred.", "",
             "These comparisons are descriptive. The intervals resample metacells and regions conditional on the fitted models; they do not estimate training-seed uncertainty. The full-study model-superiority claims remain null, and the two comparisons have no family-wise adjustment.", "",
             "## Paired lineage-contrast comparisons", "",
             "The registered endpoint is cross-fitted lineage-contrast Pearson on chr8/chr9, with 20 fixed assignments, 2,000 selected regions and 10,000 paired replicates. Each difference is cross-attention minus the named comparator.", "",
             "| Fold / held-out lineage | Comparator | Difference | Paired 95% interval | Undefined replicates |",
             "|---|---|---:|---|---:|"]
    for row in sorted(rows, key=lambda r: (r["fold"], r["model_b"])):
        delta = row["bootstrap"]["diff"]
        lines.append(f"| {row['fold']} / {row['heldout_lineage']} | {MODELS[row['model_b']]} | {number(delta['estimate'])} | [{number(delta['lo'])}, {number(delta['hi'])}] | {row['bootstrap']['n_undefined']} / 10,000 |")
    lines += ["", "## Checkpoint selection and stopping", "",
              "All checkpoints were chosen by minimum validation-metacell × chr16 BCE. Time-limited runs are censored, not converged. The six new runs have shorter prospective budgets than the reused historical runs; training duration therefore limits comparisons across folds.", "",
              "| Fold | Model | Seed | Selected validation BCE | Training-loop hours | Stop reason |",
              "|---|---|---:|---:|---:|---|"]
    for run in sorted(selection["runs"], key=lambda r: (r["fold"], r["model"])):
        lines.append(f"| {run['fold']} | {MODELS[run['model']]} | {run['seed']} | {number(run['selected']['val_bce'])} | {run['training_loop_hours']:.4f} | {run['stopped_by']} |")
    lines += ["", "## Evidence and cost", "",
              "The full evaluation files contain secondary metrics, seen/held-out strata, baseline roles, counts and measurement-noise ceilings. Positive combined-pool lineage contrast does not establish accurate prediction of variation within an unseen lineage. Region/type-mean chr8/chr9 baselines are oracles, and the variable-region subset is target-informed.", ""]
    for fold, proof in evidence["evaluations"].items():
        lines.append(f"- [Fold {fold} evaluation{' (original, reused)' if proof['reused'] else ''}]({proof['path']})")
    lines += ["- [Paired comparison JSON](uncertainty/primary_comparisons.json) and [TSV](uncertainty/primary_comparisons.tsv)",
              "- [Frozen model selection](model_selection.json), [artifact fingerprints](summary_provenance.json), and [cost ledger at completion](cost_at_completion.json)", "",
              f"The cumulative ledger accounts for **${cost['accounted_usd']:.6f}**, including conservative allowances pending final billing. This is not a finalized invoice. A further ${cost['future_inference_reserve_usd']:.6f} remains reserved within the inference/interpretation allocation, with $3 contingency retained under the cumulative $30 ceiling. Credits do not increase that ceiling.", "",
              "The original fold-1 evaluation uses the sequential point-statistic implementation; its bootstrap points can differ slightly at floating-point region-selection ties. The registered bootstrap's own points and paired intervals are used consistently here. Biological interpretation and the remaining report-scope work are separate milestones.", ""]
    output = directory / "SUMMARY.md"
    text = "\n".join(lines)
    if output.exists() and output.read_text() != text:
        raise ValueError("Refusing to replace a conflicting result summary")
    if not output.exists():
        with output.open("x") as stream:
            stream.write(text)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True)
    args = parser.parse_args()
    print(summarize(args.selection))


if __name__ == "__main__":
    main()
