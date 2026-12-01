"""Stage, run and verify one bounded interpretation job after replication completes."""

import argparse
import importlib.util
import json
import re
import subprocess
import time
from datetime import date, datetime, timezone

import numpy as np

from ml4fg import final_budget as B, final_eval as F, final_runs as R
from ml4fg.interpretation import spec as S, workflow as W

ROOT = F.ROOT
adapter_spec = importlib.util.spec_from_file_location(
    "interpret_modal", ROOT / "scripts/modal_interpret.py"
)
M = importlib.util.module_from_spec(adapter_spec)
adapter_spec.loader.exec_module(M)


def validate_outcome(outcome, job, job_sha256, spec):
    if (
        outcome.get("schema_version") != 1
        or outcome.get("status") != "complete"
        or outcome.get("error") is not None
        or outcome.get("job_id") != job["job_id"]
        or outcome.get("job_sha256") != job_sha256
        or outcome.get("spec_sha256") != job["spec_sha256"]
        or outcome.get("reservation") != job["reservation"]
    ):
        raise ValueError("Remote outcome differs from the reserved interpretation job")
    expected = {
        F.relative(W.directory(spec) / f"fold{entry['run']['fold']}.json"): entry
        for entry in spec["runs"]
    }
    paths = [item["path"] for item in outcome["receipts"]]
    if len(paths) != len(set(paths)) or set(paths) != set(expected):
        raise ValueError("Incomplete or duplicate interpretation receipts")
    runtime = outcome["runtime"]
    if (
        "T4" not in runtime["gpu"]
        or runtime["timeout_seconds"] != M.TIMEOUT
        or runtime.get("cpu") != 2
        or runtime.get("memory_gib") != 8
        or not runtime.get("torch", "").startswith("2.9.1")
        or not 0 < runtime["elapsed_seconds"] <= M.TIMEOUT
    ):
        raise ValueError("Unexpected GPU runtime")
    return expected


def validate_receipt(receipt, entry, spec, job):
    if (
        receipt.get("schema_version") != 1
        or receipt["spec_sha256"] != job["spec_sha256"]
        or receipt["run"] != entry["run"]
        or receipt["unit_ids"] != entry["unit_ids"]
        or receipt["region_ids"] != entry["region_ids"]
    ):
        raise ValueError("Inference identity mismatch")
    expected_path = F.relative(W.directory(spec) / f"fold{entry['run']['fold']}.npz")
    if receipt["artifact"]["path"] != expected_path:
        raise ValueError("Inference arrays use an unexpected output path")
    # Recompute deterministic controls from RNA inputs only; never run the model or inspect ATAC targets.
    fold = W.load_fold(entry["run"]["fold"], sequences=False)
    expression = W.TX.cell_inputs(
        fold["metacells"], "tf", fold["metacells"].obs.split.to_numpy() == "train"
    )[entry["unit_indices"]]
    records, active, controls = W.interventions(spec, entry, expression)
    if (
        receipt["interventions"] != records
        or receipt["controls"] != controls
        or receipt["active_intervention_ids"] != [item["id"] for item in active]
    ):
        raise ValueError(
            "Intervention or random-control definitions differ from frozen inputs"
        )
    runtime = receipt["runtime"]
    if (
        runtime.get("device") != "cuda"
        or runtime.get("inference_precision") != "float32, no autocast"
        or runtime.get("explicit_attention_logit_tolerance") != 1e-4
        or runtime.get("explicit_attention_logit_parity_status") != "pass"
        or not 0
        <= runtime.get("explicit_attention_logit_max_abs_difference", float("nan"))
        <= 1e-4
    ):
        raise ValueError(
            "Inference receipt lacks the passed FP32 attention parity gate"
        )
    return active, controls, expression


def validate_arrays(arrays, artifact, entry, active, controls, expression):
    n_units, n_regions = len(entry["unit_ids"]), len(entry["region_ids"])
    n_interventions, n_controls = (
        len(active),
        controls[0]["n_controls"] if controls else 0,
    )
    shapes = {
        "baseline_logits": (n_units, n_regions),
        "intervention_logits": (n_interventions, n_units, n_regions),
        "control_logits": (n_interventions, n_controls, n_units, n_regions),
        "baseline_attention": (n_interventions, n_units, n_regions, 28),
    }
    if set(arrays) != set(shapes) or set(artifact["arrays"]) != set(shapes):
        raise ValueError("Unexpected interpretation array names")
    for name, shape in shapes.items():
        value = arrays[name]
        metadata = {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": W.array_digest(value),
        }
        if (
            value.shape != shape
            or value.dtype != np.float32
            or artifact["arrays"][name] != metadata
        ):
            raise ValueError(
                f"Interpretation array shape, dtype or digest differs: {name}"
            )
    for name in ("baseline_logits", "intervention_logits", "baseline_attention"):
        if not np.isfinite(arrays[name]).all():
            raise ValueError("Nonfinite interpretation array")
    attention = arrays["baseline_attention"]
    if (attention < 0).any() or (attention > 1 + 1e-6).any():
        raise ValueError("Attention sums must be probabilities")
    for index, (item, record) in enumerate(zip(active, controls)):
        for unit, draws in enumerate(record["columns"]):
            if not np.any(expression[unit, item["indices"]]):
                if not np.array_equal(
                    arrays["intervention_logits"][index, unit],
                    arrays["baseline_logits"][unit],
                ):
                    raise ValueError(
                        "No-op intervention differs from its exact baseline"
                    )
            for control, columns in enumerate(draws):
                values = arrays["control_logits"][index, control, unit]
                if columns is None:
                    if not np.isnan(values).all():
                        raise ValueError("Unavailable controls must contain only NaN")
                elif not np.isfinite(values).all():
                    raise ValueError("Available controls must be finite")
                elif not np.any(expression[unit, columns]) and not np.array_equal(
                    values, arrays["baseline_logits"][unit]
                ):
                    raise ValueError("No-op control differs from its exact baseline")


def inputs_for(spec_path, spec, ledger_path):
    inputs = {
        F.relative(spec_path): F.sha256(spec_path),
        spec["selection_path"]: spec["selection_sha256"],
        spec["inputs_path"]: spec["inputs_sha256"],
        F.relative(ledger_path): F.sha256(ledger_path),
    }
    inputs.update(F.read_json(ROOT / spec["inputs_path"])["files"])
    for entry in spec["runs"]:
        run = entry["run"]
        inputs.update(
            {
                p: h
                for p, h in entry["data"]["files"].items()
                if p != "data/processed/pbmc/atac.h5ad"
            }
        )
        inputs.update(
            {
                run["checkpoint_path"]: run["checkpoint_sha256"],
                run["report_path"]: run["report_sha256"],
            }
        )
    scan_path = W.directory(spec) / "scan.json"
    scan = F.read_json(scan_path)
    if scan["spec_sha256"] != F.sha256(spec_path):
        raise ValueError("Scan differs from frozen analysis")
    inputs.update(
        {
            F.relative(scan_path): F.sha256(scan_path),
            scan["artifact"]["path"]: scan["artifact"]["sha256"],
        }
    )
    S.verify_files(inputs)
    return inputs


def execute(spec_path, *, modal_command="modal"):
    spec_path = F.resolve(spec_path)
    spec = S.validate(spec_path)
    if spec["grid"] != "test":
        raise ValueError("Paid interpretation is reserved for the final test analysis")
    finalization = F.read_json(
        ROOT / "results/phase7/pbmc-replication/finalization.json"
    )
    if finalization["status"] != "complete":
        raise ValueError(
            "Finish and collect replication before starting another paid worker"
        )
    if spec["selection_path"] != finalization["selection_path"]:
        raise ValueError("Use the completed replication selection")
    if {entry["run"]["fold"] for entry in spec["runs"]} != {1, 2, 3}:
        raise ValueError("Final interpretation requires all three declared folds")
    if any(
        (W.directory(spec) / f"fold{e['run']['fold']}.json").exists()
        for e in spec["runs"]
    ):
        raise ValueError(
            "Saved inference exists; collect/report it instead of repeating paid work"
        )
    pricing = F.read_json(
        ROOT / f"results/interpretability/pricing-{date.today().isoformat()}.json"
    )
    if (
        pricing["verified_date"] != date.today().isoformat()
        or pricing["t4_rate"] != B.GPU_RATES["T4"]
        or pricing["cpu_rate"] != B.CPU_RATE
        or pricing["memory_rate"] != B.RAM_RATE
    ):
        raise ValueError(
            "Current official price verification is required before new spending"
        )
    ledger_path = ROOT / "results/phase7/modal_usage.json"
    ledger = F.read_json(ledger_path)
    if B.accounting(ledger)["running_workers"]:
        raise ValueError("A paid worker is already active")
    listing = json.loads(
        subprocess.check_output(
            [modal_command, "volume", "list", "--json"], text=True, cwd=ROOT
        )
    )
    if M.VOLUME_NAME in {row["name"] for row in listing}:
        raise ValueError(
            "Unexpected existing interpretation volume needs reconciliation"
        )
    job_id = "interpret-" + spec["analysis_id"]
    journal_path = ROOT / "results/interpretability/jobs" / f"{job_id}.dispatch.json"
    if journal_path.exists():
        raise ValueError(
            "Prior dispatch requires explicit reconciliation; no automatic retry"
        )
    job_path = journal_path.with_name(f"{job_id}.job.json")
    log_path = ROOT / "data/recovery_reports" / f"{job_id}.log"
    if job_path.exists() or log_path.exists():
        raise ValueError("Prior job evidence requires explicit reconciliation")
    inputs = inputs_for(spec_path, spec, ledger_path)
    ledger["replication_budget"]["price_verified_date"] = pricing["verified_date"]
    ledger, reservation = B.reserve(
        ledger,
        job_id,
        purpose="inference",
        run_key=spec["analysis_id"],
        gpu="T4",
        timeout_seconds=M.TIMEOUT,
    )
    journal = {
        "schema_version": 1,
        "job_id": job_id,
        "status": "staging",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "reservation": reservation,
    }
    F.write_once(journal_path, journal)
    R.atomic_json(ledger_path, ledger)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        with log_path.open("x") as log:
            subprocess.run(
                [modal_command, "volume", "create", M.VOLUME_NAME],
                check=True,
                timeout=300,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            journal["volume_created_by_this_job"] = True
            R.atomic_json(journal_path, journal)
            for path in inputs:
                if path == F.relative(ledger_path):
                    continue
                subprocess.run(
                    [
                        modal_command,
                        "volume",
                        "put",
                        M.VOLUME_NAME,
                        str(ROOT / path),
                        "/" + path,
                        "--force",
                    ],
                    check=True,
                    timeout=300,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            # Reserve staging liability first, but mark a worker running only after data staging succeeds.
            ledger, reservation = B.dispatch(F.read_json(ledger_path), job_id)
            R.atomic_json(ledger_path, ledger)
            inputs[F.relative(ledger_path)] = F.sha256(ledger_path)
            job = {
                "schema_version": 1,
                "job_id": job_id,
                "purpose": "interpretation",
                "analysis_id": spec["analysis_id"],
                "spec_path": F.relative(spec_path),
                "spec_sha256": F.sha256(spec_path),
                "reservation": reservation,
                "inputs": inputs,
            }
            M.validate_job(job, ledger)
            F.write_once(job_path, job)
            for path in (F.relative(ledger_path), F.relative(job_path)):
                subprocess.run(
                    [
                        modal_command,
                        "volume",
                        "put",
                        M.VOLUME_NAME,
                        str(ROOT / path),
                        "/" + path,
                        "--force",
                    ],
                    check=True,
                    timeout=300,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            journal.update(
                status="running", reservation=reservation, job_sha256=F.sha256(job_path)
            )
            R.atomic_json(journal_path, journal)
            subprocess.run(
                [
                    modal_command,
                    "run",
                    "scripts/modal_interpret.py",
                    "--job",
                    F.relative(job_path),
                ],
                cwd=ROOT,
                check=True,
                timeout=M.TIMEOUT + 720,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

            def download(relative):
                path = ROOT / M.relative(relative)
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    raise ValueError(
                        "Collection would overwrite existing local evidence"
                    )
                subprocess.run(
                    [
                        modal_command,
                        "volume",
                        "get",
                        M.VOLUME_NAME,
                        "/" + relative,
                        str(path),
                    ],
                    check=True,
                    timeout=300,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                return path

            outcome_path = download(
                f"results/interpretability/jobs/{job_id}.outcome.json"
            )
            outcome = F.read_json(outcome_path)
            expected = validate_outcome(outcome, job, F.sha256(job_path), spec)
            for item in outcome["receipts"]:
                receipt_path = download(item["path"])
                receipt = F.read_json(receipt_path)
                if (
                    F.sha256(receipt_path) != item["sha256"]
                    or receipt["artifact"] != item["artifact"]
                ):
                    raise ValueError("Receipt hash mismatch")
                entry = expected[item["path"]]
                active, controls, expression = validate_receipt(
                    receipt, entry, spec, job
                )
                artifact = receipt["artifact"]
                download(artifact["path"])
                arrays = W.read_array_artifact(ROOT / artifact["path"], artifact)
                validate_arrays(arrays, artifact, entry, active, controls, expression)
            runtime = outcome["runtime"]
            app_ids = re.findall(r"ap-[A-Za-z0-9]+", log_path.read_text())
            ledger = B.finish(
                F.read_json(ledger_path),
                job_id,
                status="complete",
                dispatch_wall_seconds=max(
                    time.monotonic() - started, runtime["elapsed_seconds"]
                ),
                app_id=app_ids[0] if app_ids else None,
            )
            R.atomic_json(ledger_path, ledger)
            subprocess.run(
                [modal_command, "volume", "delete", M.VOLUME_NAME, "--yes"],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        journal.update(
            status="complete",
            outcome_path=F.relative(outcome_path),
            outcome_sha256=F.sha256(outcome_path),
            volume_deleted=True,
        )
        R.atomic_json(journal_path, journal)
        return journal_path
    except BaseException as error:
        journal.update(
            status="failed", error_type=type(error).__name__, error=str(error)
        )
        R.atomic_json(journal_path, journal)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", required=True)
    p.add_argument("--modal", default="modal")
    a = p.parse_args()
    print(execute(a.spec, modal_command=a.modal))


if __name__ == "__main__":
    main()
