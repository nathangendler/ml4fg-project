"""Step 4.3 midcourse results table, fold 1, built from results/ alone: validation numbers only.

Reads the step 4.3 reports (results/phase4/fold1/fold1_<model>.json) and the step 2.2 and 2.3 baselines with their
noise ceilings (results/phase2/baselines_fold1.json). Two grid cells: validation metacells x chr16 (checkpoint
selection; the mean baselines are oracles there) and validation metacells x the train-chromosome regions. Writes
results/phase4/midcourse_table.tsv (every number, full precision) and midcourse_table.md (rounded). No test cell or
test chromosome is read or scored.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"main": "main (cross-attention)", "adaln": "adaLN", "xchrom": "XChrom", "xchrom_tf": "XChrom with TF input",
          "main_reg": "main, regularized", "xchrom_s1": "XChrom, seed 1",
          "adaln_reg": "adaLN, regularized"}
BASELINES = {"region_mean": "per-region mean", "type_mean": "within-type mean", "rna_knn": "RNA nearest neighbours"}
CELLS = {"val_metacells_x_chr16": "chr16", "val_metacells_x_train_chroms": "train_chroms"}
CELL_LABELS = {"val_metacells_x_chr16": "chr16", "val_metacells_x_train_chroms": "the train-chromosome regions"}
METRICS = {"bce": "BCE", "pooled_auroc": "Pooled AUROC", "pooled_auprc": "Pooled auPR", "pearson_mean": "Pearson mean",
           "pearson_median": "Pearson median", "auroc_mean": "AUROC mean", "auroc_median": "AUROC median",
           "auprc_mean": "auPR mean", "auprc_median": "auPR median", "n_regions": "Regions scored",
           "n_constant": "Constant regions"}
CEILING = {"bce": "oracle_bce", "pooled_auroc": "oracle_pooled_auroc", "pooled_auprc": "oracle_pooled_auprc",
           "pearson_mean": "pearson_ceiling_mean", "pearson_median": "pearson_ceiling_median",
           "auroc_mean": "oracle_auroc_mean", "auroc_median": "oracle_auroc_median", "auprc_mean": "oracle_auprc_mean",
           "auprc_median": "oracle_auprc_median", "n_regions": "n_regions"}
ORACLE_WINS = [("bce", min, "region_mean"), ("bce", min, "type_mean"), ("pooled_auroc", max, "region_mean"),
               ("pooled_auroc", max, "type_mean"), ("pearson_mean", max, "type_mean")]
TOL = 1e-7


def training_summary(r: dict) -> dict:
    h = r["history"]
    key = "epoch" if "epoch" in (h[0] if h else {}) else "step"
    best = min(range(len(h)), key=lambda i: h[i]["val_bce"]) if h else None
    return {"stopped_by": r["stopped_by"], "evaluations": len(h), "best_evaluation": None if best is None else best + 1,
            f"best_{key}": None if best is None else h[best][key],
            **{f"chr16_bce_eval{i + 1}": h[i]["val_bce"] if i < len(h) else None for i in range(3)},
            "training_loop_hours": r["training_loop_hours"]}


def build(results: Path):
    base = json.loads((results / "phase2" / "baselines_fold1.json").read_text())["grid"]
    reports = {m: json.loads(p.read_text()) for m in MODELS
               if (p := results / "phase4" / "fold1" / f"fold1_{m}.json").exists()}
    rows, train = [], {}
    for m, r in reports.items():
        train[m] = training_summary(r)
        rows += [("training", "", m, "model", k, v) for k, v in train[m].items()]
    for cell, key in CELLS.items():
        g = base[cell]
        for name, b in g["models"].items():
            role, met = b["role"], b["metrics"]["all"]
            for r in reports.values():
                if name in r["scores"][key]:
                    for k in ("bce", "pooled_auroc"):
                        assert abs(r["scores"][key][name][k] - met[k]) < TOL, (cell, name, k)
            rows += [("scores", cell, name, role, k, met[k]) for k in METRICS]
        rows += [("scores", cell, m, "model", k, r["scores"][key]["model"][k])
                 for m, r in reports.items() if "model" in r["scores"][key] for k in METRICS]
        rows += [("scores", cell, "noise_ceiling", "ceiling", k, g["ceiling"]["all"][c]) for k, c in CEILING.items()]
    return rows, train, [m for m in MODELS if m not in reports]


def fmt(v):
    return "" if v is None else str(v) if isinstance(v, (int, str)) else f"{v:.4f}"


def summary(rows) -> str:
    chr16 = {(r[2], r[4]): r[5] for r in rows if r[0] == "scores" and r[1] == "val_metacells_x_chr16"}
    models = {r[2] for r in rows if r[0] == "scores" and r[3] == "model"}
    beats = sorted(MODELS[m] for m in models for k, best, o in ORACLE_WINS
                   if best(chr16[m, k], chr16[o, k]) == chr16[m, k] != chr16[o, k])
    what = "on BCE or pooled AUROC, or the within-type mean on mean Pearson (the per-region mean has Pearson 0 by construction)"
    head = (f"On chr16, {', '.join(dict.fromkeys(beats))} beat an oracle {what}." if beats else
            f"On chr16, no model beats either oracle (per-region or within-type mean) {what}.")
    return head + " XChrom has two seeds and every other model one, so main against adaLN is not resolved here."


def markdown(rows, train, missing) -> str:
    out = ["# Midcourse results, fold 1 (B cells held out), validation only", "",
           "Built by `scripts/midcourse_table.py` from `results/`. Validation metacells only; no test cell or test "
           "chromosome is scored. Mean baselines are oracles on chr16 (they average chr16 values of training metacells) "
           "and competitors on the train chromosomes. Per-region metrics exclude regions constant across units. "
           "The noise ceiling is the split-half Pearson ceiling and the observed-fraction oracle for AUROC, auPR and BCE. "
           "Regions scored excludes the constant regions; their sum is the cell's region count. "
           "Each model's chr16 row is its best of N evaluations on that same cell (checkpoint selection), so it reads "
           "optimistic; its train-chromosome row scores the same checkpoint with no selection on that cell.", "",
           summary(rows), "",
           "## Training", "",
           "| Model | Stopped by | Evaluations (passes) | Best evaluation | chr16 BCE, evaluations 1 / 2 / 3 | Training-loop hours |",
           "|---|---|---|---|---|---|"]
    for m, t in train.items():
        first = " / ".join(fmt(t[f"chr16_bce_eval{i}"]) for i in (1, 2, 3))
        out.append(f"| {MODELS[m]} | {t['stopped_by']} | {t['evaluations']} | {fmt(t['best_evaluation'])} | {first} | "
                   f"{t['training_loop_hours']:.2f} |")
    out += [f"| {MODELS[m]} | not run | | | | |" for m in missing]
    if train.get("main", {}).get("stopped_by") == "budget":
        out += ["", "The main model's budget stop was the owner's chosen end for its resumed run (`--max-hours 6.5`, "
                "`docs/DECISIONS.md`, 2026-11-10), after its tripwire tripped at evaluation 3."]
    names = {**BASELINES, **MODELS, "noise_ceiling": "noise ceiling"}
    for cell in CELLS:
        sel = [r for r in rows if r[0] == "scores" and r[1] == cell]
        out += ["", f"## Validation metacells x {CELL_LABELS[cell]}", "",
                "| Model | Role | " + " | ".join(METRICS.values()) + " |", "|---|---|" + "---|" * len(METRICS)]
        for name in dict.fromkeys(r[2] for r in sel):
            vals = {r[4]: r[5] for r in sel if r[2] == name}
            role = next(r[3] for r in sel if r[2] == name)
            out.append(f"| {names[name]} | {role} | " + " | ".join(fmt(vals.get(k)) for k in METRICS) + " |")
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "phase4")
    a = p.parse_args()
    rows, train, missing = build(a.results)
    a.out.mkdir(parents=True, exist_ok=True)
    tsv = ["table\tgrid_cell\tmodel\trole\tmetric\tvalue"] + ["\t".join(map(str, r)) for r in rows]
    (a.out / "midcourse_table.tsv").write_text("\n".join(tsv) + "\n")
    (a.out / "midcourse_table.md").write_text(markdown(rows, train, missing))


if __name__ == "__main__":
    main()
