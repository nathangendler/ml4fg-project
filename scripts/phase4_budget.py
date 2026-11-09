"""Step 4.1 budget: project GPU hours and cost from results/phase4/timing_t4.json; writes results/phase4/budget.json.

One pass is one pass over a fold's training (metacell, region) pairs plus the one chr16 evaluation that follows it
(step 4.3). A pass's training time is pairs per pass / measured pairs per second; its evaluation time is the second
measured evaluation. Prices are the us-central1 rates cited in docs/BUDGET.md. Assumptions are in ASSUMPTIONS.
"""
import json

from ml4fg.paths import ROOT

T4_SPOT, N1_STANDARD_4_SPOT = 0.208, 0.102295
PD_BALANCED_GIB_HOUR, BOOT_GIB = 0.000136986, 100
RUN_HOUR = T4_SPOT + N1_STANDARD_4_SPOT
DISK_DAY = PD_BALANCED_GIB_HOUR * BOOT_GIB * 24

TRAIN_CHROM_REGIONS = 84_473
TRAIN_METACELLS = {1: 260, 2: 191, 3: 265}
PASSES = (15, 30)
TRIPWIRE_EVALS = 3
MIDCOURSE_CAP = 10.0
PROJECT_CAP = 80.0
PHASE7_RUNS = {"main": 3, "adaln": 3, "xchrom_tf": 3, "xchrom": 1}
PHASE7_EXTRA = {"main": 1}
BM_PAIRS_CAP = 3e8
FIXED = {"knockouts_and_attention_inference": 3.0}
PROJECT_DAYS = 30
ASSUMPTIONS = [
    f"every model converges in {PASSES[0]} to {PASSES[1]} passes, the patience tail included",
    "folds 2 and 3 run at fold 1's pairs per second; their passes scale with their training metacell counts (results/phase1/folds.json)",
    f"phase 7.1 per PBMC fold: {PHASE7_RUNS}, plus {PHASE7_EXTRA} in fold 1 (PLAN step 7.1); midcourse runs are not reused",
    f"phase 7.2 bone marrow: one fold, the same model set as one PBMC fold, each run at the {BM_PAIRS_CAP:.0e}-pair cap (PLAN step 7.2) at PBMC fold 1 speed, no evaluation time",
    f"carried from PLAN section 5, not measured: {FIXED}; bucket storage (under 10 GB at $0.02 per GB-month) left out",
    f"the 100 GiB boot disk is kept for {PROJECT_DAYS} days",
    "no preemption losses",
]

timing = json.loads((ROOT / "results" / "phase4" / "timing_t4.json").read_text())
assert not timing["smoke"] and timing["runtime"]["device"] == "cuda"
models = timing["models"]


def pass_hours(name: str, fold: int = 1) -> float:
    m = models[name]
    return (TRAIN_CHROM_REGIONS * TRAIN_METACELLS[fold] / m["pairs_per_s"] + m["eval_seconds"][-1]) / 3600


per_pass = {name: {"t4_hours": pass_hours(name), "usd": pass_hours(name) * RUN_HOUR} for name in models}
run_hours = {name: [n * pass_hours(name) for n in PASSES] for name in models}
midcourse_hours = [sum(n * pass_hours(name) for name in models) for n in PASSES]
phase7_hours = [sum(k * n * pass_hours(name, fold) for fold in TRAIN_METACELLS for name, k in PHASE7_RUNS.items())
                + sum(k * n * pass_hours(name) for name, k in PHASE7_EXTRA.items()) for n in PASSES]
bm_hours = sum(k * BM_PAIRS_CAP / models[name]["pairs_per_s"] / 3600 for name, k in PHASE7_RUNS.items())
gpu_hours = [m + p + bm_hours for m, p in zip(midcourse_hours, phase7_hours)]
fixed = sum(FIXED.values()) + DISK_DAY * PROJECT_DAYS
total = [h * RUN_HOUR + fixed for h in gpu_hours]
main_run = [h * RUN_HOUR for h in run_hours["main"]]
budget = {
    "prices_usd_per_hour": {"t4_spot": T4_SPOT, "n1_standard_4_spot": N1_STANDARD_4_SPOT, "running": RUN_HOUR,
                            "boot_disk_100gib": DISK_DAY / 24},
    "assumptions": ASSUMPTIONS,
    "pairs_per_pass_fold1": TRAIN_CHROM_REGIONS * TRAIN_METACELLS[1],
    "per_pass": per_pass,
    "tripwire_main": {"evaluations": TRIPWIRE_EVALS, "t4_hours": TRIPWIRE_EVALS * pass_hours("main"),
                      "usd": TRIPWIRE_EVALS * pass_hours("main") * RUN_HOUR},
    "run_to_convergence": {name: {"t4_hours": h, "usd": [x * RUN_HOUR for x in h]} for name, h in run_hours.items()},
    "midcourse_4_3": {"t4_hours": midcourse_hours, "usd": [h * RUN_HOUR for h in midcourse_hours]},
    "phase7_pbmc": {"t4_hours": phase7_hours, "usd": [h * RUN_HOUR for h in phase7_hours]},
    "phase7_bone_marrow": {"t4_hours": bm_hours, "usd": bm_hours * RUN_HOUR},
    "fixed_usd": {**FIXED, "boot_disk": DISK_DAY * PROJECT_DAYS},
    "project": {"t4_hours": gpu_hours, "serial_gpu_days": [h / 24 for h in gpu_hours], "usd": total},
    "stop_conditions": {"project_over_80": total[1] > PROJECT_CAP, "main_run_over_10": main_run[1] > MIDCOURSE_CAP,
                        "peak_memory_14gb_or_more": max(m.get("peak_step", m.get("peak_epoch"))["max_memory_allocated_gb"] for m in models.values()) >= 14},
}
out = ROOT / "results" / "phase4" / "budget.json"
out.write_text(json.dumps(budget, indent=2) + "\n")
print(json.dumps(budget["project"]), json.dumps(budget["stop_conditions"]), out)
