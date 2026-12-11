"""Cumulative Modal reservations, before credits, without resetting at month boundaries."""
import copy
import math
import re
from datetime import date, datetime, timezone

GPU_RATES = {"T4": 0.000164, "L4": 0.000222}
CPU_RATE, RAM_RATE = 0.0000131, 0.00000222
CAPS = {"pilot": 2.0, "training": 20.0, "inference": 5.0}
TERMINAL = {"complete", "failed", "cancelled"}
# A training call may run to Modal's 24-hour function limit; its reservation still covers the whole timeout.
TIMEOUT_LIMITS = {"pilot": 600, "training": 86400, "inference": 3600}
MAX_WORKERS = 9


def _number(value, label, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"Invalid {label}")
    return float(value)


def rate(gpu, cpu=2, memory_gib=8):
    if gpu not in GPU_RATES or cpu != 2 or memory_gib != 8:
        raise ValueError("Only priced T4/L4 jobs with 2 CPU cores and 8 GiB RAM are supported")
    return GPU_RATES[gpu] + cpu * CPU_RATE + memory_gib * RAM_RATE


def validate_reservation(reservation, *, gpu=None, timeout_seconds=None, run_key=None):
    r = reservation
    if r.get("schema_version") != 1 or r.get("purpose") not in CAPS or not r.get("job_id") or not r.get("run_key"):
        raise ValueError("Incomplete reservation identity")
    if r.get("status") not in {"reserved", "running"}:
        raise ValueError("Reservation is not available for execution")
    for key, expected in (("gpu", gpu), ("timeout_seconds", timeout_seconds), ("run_key", run_key)):
        if expected is not None and r.get(key) != expected:
            raise ValueError(f"Reservation {key} mismatch")
    timeout = _number(r.get("timeout_seconds"), "timeout_seconds", 1)
    if timeout > TIMEOUT_LIMITS[r["purpose"]]:
        raise ValueError("Reservation exceeds bounded task timeout")
    if r.get("startup_timeout_seconds") != 120 or r.get("shutdown_seconds") != 10:
        raise ValueError("Startup and shutdown must be reserved")
    expected_rate = rate(r.get("gpu"), r.get("cpu"), r.get("memory_gib"))
    if not math.isclose(_number(r.get("rate_usd_per_second"), "rate"), expected_rate, abs_tol=1e-12):
        raise ValueError("Price does not match verified GPU+CPU+RAM rates")
    try:
        date.fromisoformat(r["price_verified_date"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Missing price verification date") from exc
    overhead = _number(r.get("overhead_usd"), "overhead_usd", 0.10)
    minimum = (timeout + 130) * expected_rate + overhead
    if _number(r.get("reserved_usd"), "reserved_usd") + 1e-9 < minimum:
        raise ValueError("Reservation omits timeout, startup, shutdown, or overhead costs")


def initialize(ledger, price_verified_date):
    """Return an extended ledger without replacing the earlier evaluation history."""
    out = copy.deepcopy(ledger)
    if out.get("budget_usd") != 30 or out.get("budget_applies_across_months") is not True:
        raise ValueError("The cumulative $30 budget must be explicit")
    date.fromisoformat(price_verified_date)
    if "replication_budget" not in out:
        prior = _number(out.get("project_spend_confirmed_usd"), "prior confirmed spend") + _number(
            out.get("pending_reservation_usd"), "prior pending reservation")
        out["replication_budget"] = {
            "schema_version": 1, "prior_accounted_usd": prior,
            "price_verified_date": price_verified_date, "pricing_source": "https://modal.com/pricing",
            "purpose_caps_usd": CAPS.copy(), "contingency_usd": 3.0,
            "reservations": [], "note": "Prior allowance includes pending evaluation charges; credits never replenish this cap."}
    return _refresh(out)


def accounting(ledger):
    if ledger.get("budget_usd") != 30 or ledger.get("budget_applies_across_months") is not True:
        raise ValueError("The cumulative $30 budget must be explicit")
    b = ledger["replication_budget"]
    if b.get("purpose_caps_usd") != CAPS or b.get("contingency_usd") != 3:
        raise ValueError("Budget allocations or contingency changed")
    totals = dict.fromkeys(CAPS, 0.0)
    ids, running = set(), 0
    for r in b["reservations"]:
        if r["job_id"] in ids or r["purpose"] not in CAPS:
            raise ValueError("Duplicate or invalid budget reservation")
        ids.add(r["job_id"])
        if r["status"] in {"reserved", "running"}:
            validate_reservation(r)
            cost = r["reserved_usd"]
            running += r["status"] == "running"
        elif r["status"] in TERMINAL:
            cost = _number(r.get("accounted_usd"), "completed job cost")
        else:
            raise ValueError("Unknown reservation status")
        totals[r["purpose"]] += cost
    if running > MAX_WORKERS:
        raise ValueError(f"At most {MAX_WORKERS} paid workers may run at a time")
    prior = _number(b.get("prior_accounted_usd"), "prior allowance")
    total = prior + sum(totals.values())
    future_inference = max(0, CAPS["inference"] - totals["inference"])
    return {"accounted_usd": total, "by_purpose_usd": totals,
            "future_inference_reserve_usd": future_inference,
            "remaining_usd": 30 - total, "running_workers": running}


def _refresh(ledger):
    a = accounting(ledger)
    ledger["project_estimated_or_reserved_usd"] = a["accounted_usd"]
    ledger["pending_reservation_usd"] = max(0, a["accounted_usd"] - ledger["project_spend_confirmed_usd"])
    ledger["remaining_unreserved_usd"] = a["remaining_usd"]
    return ledger


def reservation(job_id, *, purpose, run_key, gpu, timeout_seconds, price_verified_date, overhead_usd=0.10):
    """A reservation covering the whole timeout, startup, shutdown and overhead; not yet in any ledger."""
    r = {"schema_version": 1, "job_id": job_id, "purpose": purpose, "run_key": run_key,
         "gpu": gpu, "cpu": 2, "memory_gib": 8, "timeout_seconds": timeout_seconds,
         "startup_timeout_seconds": 120, "shutdown_seconds": 10, "overhead_usd": overhead_usd,
         "rate_usd_per_second": rate(gpu), "status": "reserved",
         "price_verified_date": price_verified_date,
         "reserved_at_utc": datetime.now(timezone.utc).isoformat()}
    r["reserved_usd"] = round((timeout_seconds + 130) * rate(gpu) + overhead_usd, 9)
    validate_reservation(r)
    return r


def reserve(ledger, job_id, *, purpose, run_key, gpu, timeout_seconds, overhead_usd=0.10):
    """Return a new ledger and reservation, admitting only fully bounded work."""
    out = copy.deepcopy(ledger)
    b = out["replication_budget"]
    if purpose not in CAPS or any(r["job_id"] == job_id for r in b["reservations"]):
        raise ValueError("Invalid purpose or duplicate job ID")
    r = reservation(job_id, purpose=purpose, run_key=run_key, gpu=gpu, timeout_seconds=timeout_seconds,
                    price_verified_date=b["price_verified_date"], overhead_usd=overhead_usd)
    b["reservations"].append(r)
    a = accounting(out)
    if (a["accounted_usd"] + a["future_inference_reserve_usd"] > 27 + 1e-9
            or any(a["by_purpose_usd"][p] > cap + 1e-9 for p, cap in CAPS.items())):
        raise ValueError("Insufficient budget including final inference and contingency reserves")
    return _refresh(out), copy.deepcopy(r)


def concurrent(reservation):
    """A data-v2 training reservation, whose run key ends in its variant: the only kind that may run beside another
    worker."""
    return (reservation["purpose"] == "training"
            and re.search(r"/v2-size\d+-(plain|deviation)$", reservation["run_key"]) is not None)


def dispatch(ledger, job_id, max_workers=1):
    """Bind a reservation to an active worker before calling Modal, while fewer than `max_workers` (at most
    MAX_WORKERS) run. The replication and interpretation dispatchers keep the default of one; with more, the
    reservation and every running one must be data-v2 training."""
    out = copy.deepcopy(ledger)
    if not 1 <= max_workers <= MAX_WORKERS:
        raise ValueError(f"At most {MAX_WORKERS} paid workers may run at a time")
    if max_workers > 1 and not all(concurrent(r) for r in out["replication_budget"]["reservations"]
                                   if r["job_id"] == job_id or r["status"] == "running"):
        raise ValueError("Only data-v2 training workers may run beside each other")
    if accounting(out)["running_workers"] >= max_workers:
        raise ValueError("Another paid worker is running" if max_workers == 1 else
                         f"{max_workers} paid workers are already running")
    r = next(r for r in out["replication_budget"]["reservations"] if r["job_id"] == job_id)
    if r["status"] != "reserved":
        raise ValueError("Job is not reserved")
    validate_reservation(r)
    r.update(status="running", started_at_utc=datetime.now(timezone.utc).isoformat())
    return _refresh(out), copy.deepcopy(r)


def finish(ledger, job_id, *, status, dispatch_wall_seconds=None, app_id=None, billing=None):
    """Failures retain full liability unless a measured upper bound is supplied."""
    if status not in TERMINAL:
        raise ValueError("A terminal status is required")
    out = copy.deepcopy(ledger)
    r = next(r for r in out["replication_budget"]["reservations"] if r["job_id"] == job_id)
    if r["status"] not in {"reserved", "running"}:
        raise ValueError("Job was already closed")
    if status == "cancelled" and r["status"] == "reserved":
        cost = 0.0
    elif dispatch_wall_seconds is None:
        cost = r["reserved_usd"]
    else:
        seconds = _number(dispatch_wall_seconds, "dispatch_wall_seconds")
        cost = (seconds + r["shutdown_seconds"]) * r["rate_usd_per_second"] + r["overhead_usd"]
    r.update(status=status, accounted_usd=round(cost, 9), dispatch_wall_seconds=dispatch_wall_seconds,
             app_id=app_id, billing_observation=billing, cost_status="upper_bound_pending_final_billing",
             finished_at_utc=datetime.now(timezone.utc).isoformat())
    return _refresh(out)
