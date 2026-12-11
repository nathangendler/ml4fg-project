"""Google Cloud credit ledger for runs on the project's T4 VM (`results/phase7/gcp_usage.json`).

A plan is admitted only if the spend recorded so far, the worst case of every plan still open, and the new plan's
worst case together stay within the cap. A plan's worst case is VM hours at the recorded on-demand price: each run's
cumulative `max_hours` cap, its per-run overhead once per attempt, the work lost before each retry, and one
session overhead. Measured VM uptime replaces the plan's worst case once the plan closes: the driver's sessions, plus
each counted start the driver never saw, charged at its boot deadline.
"""
import copy
import math
from datetime import date, datetime

SCHEMA = 1


def _positive(value, label, minimum=0.0):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"Invalid {label}")
    return float(value)


def hourly_usd(price):
    """VM running cost per hour: one T4, the n1-standard-4 cores and memory, and the boot disk."""
    return (price["t4_usd_per_hour"] + price["vcpus"] * price["n1_core_usd_per_hour"]
            + price["memory_gib"] * price["n1_ram_usd_per_gib_hour"]
            + price["disk_gib"] * price["pd_balanced_usd_per_gib_month"] / price["hours_per_month"])


def worst_case(ledger, caps, retries):
    """Worst-case VM hours and USD for runs with cumulative caps `caps` ({run_key: max_hours}), each retried at most
    `retries` times after a failure."""
    o, rate = ledger["overheads"], hourly_usd(ledger["price"])
    if type(retries) is not int or retries < 0:
        raise ValueError("Invalid retries")
    training = sum(_positive(h, "max_hours", 1e-9) for h in caps.values())
    per_run = len(caps) * (o["per_run_hours"] * (1 + retries) + o["lost_work_hours_per_retry"] * retries)
    vm_hours = training + per_run + o["per_session_hours"]
    other = ledger["price"]["storage_and_egress_usd_per_plan"]
    return {"training_hours": training, "run_overhead_hours": per_run, "session_overhead_hours": o["per_session_hours"],
            "vm_hours": vm_hours, "usd_per_vm_hour": rate, "vm_usd": vm_hours * rate,
            "storage_and_egress_usd": other, "total_usd": vm_hours * rate + other}


def committed_usd(ledger):
    """Recorded spend plus, per plan, its measured cost once closed or its worst case while open."""
    total = _positive(ledger["spent_before_usd"], "spent_before_usd")
    for plan in ledger["plans"]:
        if plan["status"] == "closed":
            total += _positive(plan["measured"]["usd"], "measured usd")
        elif plan["status"] == "admitted":
            total += _positive(plan["worst_case"]["total_usd"], "worst case")
        else:
            raise ValueError(f"Unknown plan status: {plan['status']}")
    return total


def reservation(plan_id, run_key, max_hours, ledger, retries):
    o = ledger["overheads"]
    overhead = o["per_run_hours"] * (1 + retries) + o["lost_work_hours_per_retry"] * retries
    rate = hourly_usd(ledger["price"])
    r = {"schema_version": SCHEMA, "provider": "gcp", "purpose": "training", "status": "reserved",
         "plan_id": plan_id, "run_key": run_key, "max_hours": max_hours, "overhead_hours": overhead,
         "rate_usd_per_hour": rate, "reserved_usd": round((max_hours + overhead) * rate, 9),
         "price_checked": ledger["price"]["checked"]}
    validate_reservation(r, run_key=run_key)
    return r


def validate_reservation(r, *, run_key=None):
    """A GCP training reservation as `final_runs.run_one` accepts it: bound to its run and covering its cap."""
    if r.get("schema_version") != SCHEMA or r.get("provider") != "gcp" or r.get("purpose") != "training":
        raise ValueError("Incomplete reservation identity")
    if not r.get("plan_id") or not r.get("run_key") or r.get("status") != "reserved":
        raise ValueError("Reservation is not available for execution")
    if run_key is not None and r["run_key"] != run_key:
        raise ValueError("Reservation run_key mismatch")
    hours = _positive(r.get("max_hours"), "max_hours", 1e-9) + _positive(r.get("overhead_hours"), "overhead_hours")
    if _positive(r.get("reserved_usd"), "reserved_usd") + 1e-9 < hours * _positive(r.get("rate_usd_per_hour"), "rate", 1e-9):
        raise ValueError("Reservation omits its hours or overhead")
    try:
        date.fromisoformat(r["price_checked"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Missing price check date") from exc


def admit(ledger, plan):
    """A new ledger with `plan` admitted, or ValueError when the committed total would pass the cap."""
    if any(p["plan_id"] == plan["plan_id"] for p in ledger["plans"]):
        raise ValueError("Duplicate plan ID")
    for r in plan["runs"]:
        validate_reservation(r)
    total = committed_usd(ledger) + plan["worst_case"]["total_usd"]
    if total > ledger["cap_usd"] + 1e-9:
        raise ValueError(f"Worst case ${plan['worst_case']['total_usd']:.2f} on top of ${committed_usd(ledger):.2f} "
                         f"committed exceeds the ${ledger['cap_usd']} cap")
    out = copy.deepcopy(ledger)
    out["plans"].append(copy.deepcopy(plan) | {"status": "admitted"})
    return out


def count_start(ledger, plan_id):
    """A new ledger with one more VM start on the plan, written before the start command runs."""
    out = copy.deepcopy(ledger)
    plan = next(p for p in out["plans"] if p["plan_id"] == plan_id)
    plan["starts"] = plan.get("starts", 0) + 1
    return out


def session_hours(session, boot_hours):
    """One VM session's uptime: the driver's first to last timestamp plus the boot and shutdown around it."""
    start = datetime.fromisoformat(session["started_at"])
    end = datetime.fromisoformat(session.get("ended_at") or session["last_seen_at"])
    return max(0.0, (end - start).total_seconds() / 3600) + boot_hours


def record_uptime(ledger, plan_id, sessions, final):
    """Replace a plan's measured uptime with the driver's sessions; close it when `final`. A counted start with no
    driver session is charged the session overhead its boot deadline allows, plus the boot and shutdown around it."""
    out = copy.deepcopy(ledger)
    plan = next(p for p in out["plans"] if p["plan_id"] == plan_id)
    if plan["status"] == "closed":
        raise ValueError("Plan already closed")
    boot = out["overheads"]["boot_hours_per_session"]
    unseen = max(0, plan.get("starts", 0) - len(sessions))
    hours = sum(session_hours(s, boot) for s in sessions) + unseen * (plan["worst_case"]["session_overhead_hours"]
                                                                       + boot)
    rate = hourly_usd(out["price"])
    plan["measured"] = {"sessions": sessions, "vm_hours": hours, "usd_per_vm_hour": rate,
                        "usd": hours * rate + out["price"]["storage_and_egress_usd_per_plan"],
                        "unseen_starts": unseen,
                        "source": "driver session timestamps plus boot_hours_per_session each, and session overhead "
                                  "plus boot_hours_per_session per start the driver never saw, at the recorded price"}
    if final:
        plan["status"] = "closed"
    return out
