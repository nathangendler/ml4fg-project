"""Step 4.1 budget: project GPU hours and cost from the T4 timing; writes results/phase4/budget.json.

One pass is one pass over a fold's training (metacell, region) pairs plus the one chr16 evaluation that follows it
(step 4.3). A pass's training time is pairs per pass / measured pairs per second; its evaluation time is the last
measured evaluation. Prices are the us-central1 rates cited in docs/BUDGET.md. Every range is (low, high): low runs
every model at the low end of its PASSES range, high at the high end. Assumptions are in ASSUMPTIONS.
"""
import argparse
import json
from pathlib import Path

from ml4fg.paths import ROOT

T4_SPOT, N1_STANDARD_4_SPOT = 0.208, 0.102295
PD_BALANCED_GIB_HOUR, BOOT_GIB = 0.000136986, 100
RUN_HOUR = T4_SPOT + N1_STANDARD_4_SPOT
DISK_DAY = PD_BALANCED_GIB_HOUR * BOOT_GIB * 24

TRAIN_CHROM_REGIONS = 84_473
TRAIN_METACELLS = {1: 260, 2: 191, 3: 265}
PASSES = {"main": (15, 30), "adaln": (15, 30), "xchrom": (15, 100), "xchrom_tf": (15, 100)}
TRIPWIRE_EVALS = 3
MIDCOURSE_CAP, PROJECT_CAP, MEMORY_CAP_GB = 10.0, 80.0, 14.0
PHASE7_RUNS = {"main": 3, "adaln": 3, "xchrom_tf": 3, "xchrom": 1}
PHASE7_EXTRA = {"main": 1}
BM_PAIRS_CAP = 3e8
BM_PASS_PAIRS = BM_PAIRS_CAP / 2
FIXED = {"knockouts_and_attention_inference": 3.0}
DEFERRED = {"scbasset_fold1": 1.0}
PROJECT_DAYS = 30
ASSUMPTIONS = [
    f"passes to convergence, the 10-evaluation patience tail included: {PASSES}",
    "XChrom's wider range: in the step 2.5 gate (512 regions, 4 steps per epoch) its best chr16 BCE came at epochs 30 and 50, "
    "120 to 200 steps, under one full-data pass of 660 steps, but the gate's chr16 BCE never settled over 600 epochs",
    "folds 2 and 3 run at fold 1's pairs per second and evaluation time; their passes scale with their training metacell counts (results/phase1/folds.json)",
    f"phase 7.1 per PBMC fold: {PHASE7_RUNS}, plus {PHASE7_EXTRA} in fold 1 (PLAN step 7.1); midcourse runs are not reused",
    f"phase 7.2 bone marrow: the length rule is open. The total uses each of one fold's runs ({PHASE7_RUNS}) stopped at the "
    f"{BM_PAIRS_CAP:.0e}-pair cap of PLAN step 7.2; the alternative runs each to convergence at {BM_PASS_PAIRS:.1e} pairs per pass "
    "(PLAN section 5: about 2 passes at the cap); both at PBMC fold 1 speed",
    f"carried from PLAN section 5, not measured: {FIXED}; bucket storage (under 10 GB at $0.02 per GB-month) left out",
    f"deferred and not in the totals, PLAN section 5 estimate: {DEFERRED} (scBasset is cut for the midcourse, DECISIONS line of 2026-11-09)",
    f"the 100 GiB boot disk is kept for {PROJECT_DAYS} days",
    "no preemption losses",
]

p = argparse.ArgumentParser()
p.add_argument("--timing", type=Path, default=ROOT / "results" / "phase4" / "timing_t4.json")
p.add_argument("--out", type=Path, default=ROOT / "results" / "phase4" / "budget.json")
args = p.parse_args()

timing = json.loads(args.timing.read_text())
assert not timing["smoke"] and timing["runtime"]["device"] == "cuda"
models = timing["models"]
pps = {name: m["pairs_per_s"] for name, m in models.items()}
SCENARIOS = (0, 1)


def pass_hours(name: str, fold: int = 1, pairs: float | None = None) -> float:
    pairs = TRAIN_CHROM_REGIONS * TRAIN_METACELLS[fold] if pairs is None else pairs
    return (pairs / pps[name] + models[name]["eval_seconds"][-1]) / 3600


def usd(hours):
    return [h * RUN_HOUR for h in hours] if isinstance(hours, list) else hours * RUN_HOUR


run_hours = {name: [PASSES[name][s] * pass_hours(name) for s in SCENARIOS] for name in models}
midcourse = [sum(PASSES[name][s] * pass_hours(name) for name in models) for s in SCENARIOS]
phase7 = [sum(k * PASSES[name][s] * pass_hours(name, fold) for fold in TRAIN_METACELLS for name, k in PHASE7_RUNS.items())
          + sum(k * PASSES[name][s] * pass_hours(name) for name, k in PHASE7_EXTRA.items()) for s in SCENARIOS]
bm_cap = sum(k * BM_PAIRS_CAP / pps[name] / 3600 for name, k in PHASE7_RUNS.items())
bm_converge = [sum(k * PASSES[name][s] * pass_hours(name, pairs=BM_PASS_PAIRS) for name, k in PHASE7_RUNS.items()) for s in SCENARIOS]
fixed = sum(FIXED.values()) + DISK_DAY * PROJECT_DAYS
gpu = [m + q + bm_cap for m, q in zip(midcourse, phase7)]
gpu_bm_converge = [m + q + b for m, q, b in zip(midcourse, phase7, bm_converge)]
total = [usd(h) + fixed for h in gpu]
peak = max(m.get("peak_step", m.get("peak_epoch"))["max_memory_allocated_gb"] for m in models.values())
budget = {
    "prices_usd_per_hour": {"t4_spot": T4_SPOT, "n1_standard_4_spot": N1_STANDARD_4_SPOT, "running": RUN_HOUR,
                            "boot_disk_100gib": DISK_DAY / 24},
    "assumptions": ASSUMPTIONS,
    "passes": PASSES,
    "pairs_per_pass_fold1": TRAIN_CHROM_REGIONS * TRAIN_METACELLS[1],
    "per_pass": {name: {"t4_hours": pass_hours(name), "usd": usd(pass_hours(name))} for name in models},
    "tripwire_main": {"evaluations": TRIPWIRE_EVALS, "t4_hours": TRIPWIRE_EVALS * pass_hours("main"),
                      "usd": usd(TRIPWIRE_EVALS * pass_hours("main"))},
    "run_to_convergence": {name: {"t4_hours": h, "usd": usd(h)} for name, h in run_hours.items()},
    "midcourse_4_3": {"t4_hours": midcourse, "usd": usd(midcourse)},
    "phase7_pbmc": {"t4_hours": phase7, "usd": usd(phase7)},
    "phase7_bone_marrow_at_cap": {"t4_hours": bm_cap, "usd": usd(bm_cap)},
    "phase7_bone_marrow_to_convergence": {"t4_hours": bm_converge, "usd": usd(bm_converge)},
    "fixed_usd": {**FIXED, "boot_disk": DISK_DAY * PROJECT_DAYS},
    "deferred_usd": DEFERRED,
    "project": {"t4_hours": gpu, "serial_gpu_days": [h / 24 for h in gpu], "usd": total},
    "project_if_bone_marrow_converges": {"t4_hours": gpu_bm_converge, "serial_gpu_days": [h / 24 for h in gpu_bm_converge],
                                         "usd": [usd(h) + fixed for h in gpu_bm_converge]},
    "stop_conditions": {"project_over_80": total[1] > PROJECT_CAP, "main_run_over_10": usd(run_hours["main"][1]) > MIDCOURSE_CAP,
                        "midcourse_over_10": usd(midcourse[1]) > MIDCOURSE_CAP, "peak_memory_14gb_or_more": peak >= MEMORY_CAP_GB},
}
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(budget, indent=2) + "\n")
print(json.dumps(budget["project"]), json.dumps(budget["stop_conditions"]), args.out)
