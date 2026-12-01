"""Regenerate controlled biological-interpretation tables and figures from saved arrays."""

import csv
import io
import json

import numpy as np

from ml4fg import final_eval as F
from . import spec as S, workflow as W


def write_table(path, rows):
    columns = sorted({key for row in rows for key in row})
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream, fieldnames=columns, delimiter="\t", lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                key: json.dumps(value, sort_keys=True)
                if isinstance(value, (list, dict))
                else ""
                if value is None
                else value
                for key, value in row.items()
            }
        )
    text = stream.getvalue()
    if path.exists() and path.read_text() != text:
        raise ValueError(f"Refusing conflicting regenerated table: {path}")
    if not path.exists():
        path.write_text(text)


def figures(spec, rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folds = sorted({entry["run"]["fold"] for entry in spec["runs"]})
    cells = sorted({row["cell_type"] for row in rows["knockout"]})
    labels = spec["focal_tfs"]
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for kind, title, center in [
        (
            "knockout",
            "Group knockout: motif contrast minus matched random-control contrast",
            0,
        ),
        ("attention", "Group attention versus motif-bearing stem footprints", 0.5),
    ]:
        selected = [
            r
            for r in rows[kind]
            if r["intervention"] == "group" or r["tf"] == spec["negative_control"]
        ]
        values = [r.get("estimate") for r in selected if r.get("estimate") is not None]
        spread = max(
            [abs(float(value) - center) for value in values]
            + [0.001 if kind == "knockout" else 0.05]
        )
        fig, axes = plt.subplots(
            1,
            len(folds),
            figsize=(max(6, len(folds) * 5.1), 7.6),
            squeeze=False,
            layout="constrained",
        )
        cmap = plt.colormaps["RdBu_r"].copy()
        cmap.set_bad("#e4e4e4")
        for ax, fold in zip(axes[0], folds):
            matrix = np.full((len(cells), len(labels)), np.nan)
            lookup = {
                (r["cell_type"], r["tf"]): r for r in selected if r["fold"] == fold
            }
            for i, cell in enumerate(cells):
                for j, tf in enumerate(labels):
                    row = lookup.get((cell, tf), {})
                    value = row.get("estimate")
                    if value is not None:
                        matrix[i, j] = value
                    else:
                        ax.text(j, i, "×", ha="center", va="center", color="#666666")
                    low, high = row.get("ci_low"), row.get("ci_high")
                    if (
                        low is not None
                        and high is not None
                        and (low > center or high < center)
                    ):
                        ax.text(
                            j,
                            i,
                            "•",
                            ha="center",
                            va="center",
                            color="black",
                            fontsize=10,
                        )
            im = ax.imshow(
                matrix,
                cmap=cmap,
                vmin=center - spread,
                vmax=center + spread,
                aspect="auto",
            )
            ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
            ax.set_yticks(range(len(cells)), cells, fontsize=8)
            ax.set_title(f"Fold {fold}, seed 0")
            ax.tick_params(length=0)
        fig.colorbar(
            im,
            ax=axes.ravel().tolist(),
            shrink=0.7,
            label="Adjusted probability drop"
            if kind == "knockout"
            else "Matched token AUROC",
        )
        scope = (
            "Validation sanity only; "
            if spec["grid"] == "val"
            else "Final descriptive analysis; "
        )
        scope += f"{len(spec['runs'][0]['region_ids'])} regions; "
        scope += ", ".join(
            f"fold {entry['run']['fold']}: {len(entry['unit_ids'])} metacells"
            for entry in spec["runs"]
        )
        fig.suptitle(title + "\n" + scope, fontsize=12)
        fig.supxlabel(
            "× unavailable; • conditional 95% interval excludes reference (0 effect / 0.5 AUROC).\n"
            "No dot: interval includes reference or is undefined; see tables.\n"
            "Focal groups use trained TFClass members; final column is the singleton negative control.\n"
            "Singleton results and intervals are in the tables.",
            fontsize=8,
        )
        for suffix in ("png", "svg"):
            path = output / f"{kind}.{suffix}"
            fig.savefig(path, dpi=180, bbox_inches="tight")
            paths.append(F.relative(path))
        plt.close(fig)
    return paths


def report(spec_path, *, from_tables=False):
    spec = S.validate(spec_path)
    destination = F.resolve(spec_path).parent
    results_path = destination / "statistics.json"
    if from_tables:
        saved = F.read_json(results_path)
        if saved["spec_sha256"] != F.sha256(F.resolve(spec_path)):
            raise ValueError("Saved statistics have another specification")
        rows = saved["rows"]
        receipts = saved["inference_receipts"]
    else:
        spec, rows, receipts = W.collect_rows(spec_path)
        F.write_once(
            results_path,
            {
                "schema_version": 1,
                "spec_sha256": F.sha256(F.resolve(spec_path)),
                "rows": rows,
                "inference_receipts": receipts,
            },
        )
    for kind, values in rows.items():
        write_table(destination / f"{kind}.tsv", values)
    figure_paths = figures(
        spec, rows, F.ROOT / "figures/interpretability" / spec["analysis_id"]
    )
    coverage = {
        kind: {
            "total": len(values),
            "estimated": sum(r.get("estimate") is not None for r in values),
            "unavailable": sum(r.get("estimate") is None for r in values),
        }
        for kind, values in rows.items()
        if kind != "eligibility"
    }
    summary = {
        "schema_version": 1,
        "analysis_id": spec["analysis_id"],
        "grid": spec["grid"],
        "spec_sha256": F.sha256(F.resolve(spec_path)),
        "selection_sha256": spec["selection_sha256"],
        "coverage": coverage,
        "folds": [e["run"]["fold"] for e in spec["runs"]],
        "metacells_by_fold": {
            str(e["run"]["fold"]): len(e["unit_ids"]) for e in spec["runs"]
        },
        "regions": len(spec["runs"][0]["region_ids"]),
        "bootstrap_replicates": spec["parameters"]["bootstrap_replicates"],
        "inference_receipts": receipts,
        "tables": {
            kind: {
                "path": F.relative(destination / f"{kind}.tsv"),
                "sha256": F.sha256(destination / f"{kind}.tsv"),
            }
            for kind in rows
        },
        "statistics_sha256": F.sha256(results_path),
        "figures": figure_paths,
        "limitations": [
            "Descriptive sensitivity of fitted models; no causal regulation or physical-binding inference.",
            "One fitted training seed; intervals condition on this model and the selected PBMC dataset.",
            "Identifier-selected region subset and metacells do not establish external-dataset or donor generalization.",
            "Random controls match expressed key count, not expression mass or every TF property.",
            "DNA self-attention precedes cross-attention; nominal stem footprints are positional associations.",
            "Untrained focal TFs and their anchored groups are unavailable; missing estimates are not zero effects.",
            "Exploratory intervals are not corrected for the many TF/cell-type contrasts.",
        ],
    }
    F.write_once(destination / "summary.json", summary)
    lines = [
        f"# Controlled TF interpretation: {spec['analysis_id']}",
        "",
        f"Grid: **{spec['grid']}**; folds {summary['folds']}, seed 0, {summary['regions']} deterministically selected regions. "
        f"The specification was frozen before examining intervention effects. There are 32 matched random controls and {summary['bootstrap_replicates']} paired bootstrap replicates.",
        "",
        "The tables retain singleton and trained-member group interventions, all declared cell types, null/negative effects, and unavailable cases. "
        "Figures display focal groups and the singleton negative control. Intervals resample whole metacells and whole region occurrences, repeating GC matching; they do not treat tokens as independent observations.",
        "",
        "| Analysis | Estimates | Unavailable | Total |",
        "|---|---:|---:|---:|",
    ]
    lines += [
        f"| {kind} | {c['estimated']} | {c['unavailable']} | {c['total']} |"
        for kind, c in sorted(coverage.items())
    ]
    lines += [
        "",
        "See [the frozen specification](analysis_spec.json), [eligibility](eligibility.tsv), [knockout effects](knockout.tsv), "
        "[attention associations](attention.tsv), and [machine-readable summary](summary.json).",
        "",
        *["- " + limitation for limitation in summary["limitations"]],
        "",
    ]
    text = "\n".join(lines)
    path = destination / "README.md"
    if path.exists() and path.read_text() != text:
        raise ValueError("Conflicting report text")
    if not path.exists():
        path.write_text(text)
    return destination / "summary.json"
