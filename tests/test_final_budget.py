import copy

import pytest

from ml4fg import final_budget as B


def ledger():
    return B.initialize({"budget_usd": 30, "budget_applies_across_months": True,
                         "project_spend_confirmed_usd": 0, "pending_reservation_usd": 0.5,
                         "jobs": [{"model": "existing", "status": "complete"}]}, "2026-11-29")


def reserve(x, name="pilot-t4", **kw):
    return B.reserve(x, name, purpose=kw.pop("purpose", "pilot"), run_key="pilot/T4",
                     gpu=kw.pop("gpu", "T4"), timeout_seconds=kw.pop("timeout_seconds", 600), **kw)


def test_reservation_includes_all_resources_and_preserves_prior_history():
    old = ledger()
    new, r = reserve(old)
    assert r["reserved_usd"] == pytest.approx(730 * (0.000164 + 2 * 0.0000131 + 8 * 0.00000222) + 0.1)
    assert new["jobs"] == old["jobs"] and not old["replication_budget"]["reservations"]
    assert new["remaining_unreserved_usd"] == pytest.approx(29.5 - r["reserved_usd"])


def test_month_boundary_and_credits_never_reset_accounting():
    x, r = reserve(ledger())
    x["closing"] = {"billing_cycle": "2026-12", "billed_cost": 0, "credits": 30}
    x = B.initialize(x, "2026-12-01")
    assert B.accounting(x)["accounted_usd"] == pytest.approx(0.5 + r["reserved_usd"])


@pytest.mark.parametrize("field,value", [("reserved_usd", 0.01), ("cpu", 1), ("memory_gib", 4),
                                       ("price_verified_date", None), ("rate_usd_per_second", 0.000164),
                                       ("startup_timeout_seconds", 0), ("timeout_seconds", 601)])
def test_incomplete_or_underpriced_reservation_is_rejected(field, value):
    _, r = reserve(ledger())
    r[field] = value
    with pytest.raises(ValueError):
        B.validate_reservation(r)


def reserve_v2(x, name, variant="v2-size30-plain"):
    return B.reserve(x, name, purpose="training", run_key=f"fold1/main_reg/seed0/{variant}", gpu="T4",
                     timeout_seconds=600)


def test_jobs_cannot_share_identity_and_at_most_nine_v2_workers_run_concurrently():
    x, _ = reserve(ledger())
    with pytest.raises(ValueError):
        reserve(x)
    x, _ = reserve_v2(x, "v2-a")
    x, _ = reserve_v2(x, "v2-b", "v2-size10-deviation")
    x, _ = B.dispatch(x, "v2-a")
    with pytest.raises(ValueError, match="Another paid worker is running"):
        B.dispatch(x, "v2-b")
    x, _ = B.dispatch(x, "v2-b", max_workers=9)
    assert B.accounting(x)["running_workers"] == 2
    full = copy.deepcopy(x)
    running = full["replication_budget"]["reservations"]
    running += [dict(running[1], job_id=f"extra-{i}") for i in range(7)]
    assert B.accounting(full)["running_workers"] == 9
    extra = copy.deepcopy(full)
    extra["replication_budget"]["reservations"].append(dict(running[1], job_id="tenth", status="reserved"))
    with pytest.raises(ValueError, match="9 paid workers are already running"):
        B.dispatch(extra, "tenth", max_workers=9)
    with pytest.raises(ValueError, match="At most 9 paid workers"):
        B.dispatch(extra, "tenth", max_workers=10)
    extra["replication_budget"]["reservations"][-1]["status"] = "running"
    with pytest.raises(ValueError, match="At most 9 paid workers"):
        B.accounting(extra)
    with pytest.raises(ValueError):
        B.validate_reservation(x["replication_budget"]["reservations"][0], gpu="L4")


@pytest.mark.parametrize("purpose,run_key,timeout", [
    ("inference", "analysis-a", 900), ("pilot", "pilot/T4", 600), ("training", "fold1/main_reg/seed0", 3600),
    ("inference", "fold1/main_reg/seed0/v2-size30-plain", 900)])
def test_a_v2_worker_cannot_join_a_running_single_worker_job(purpose, run_key, timeout):
    x, _ = B.reserve(ledger(), "solo", purpose=purpose, run_key=run_key, gpu="T4", timeout_seconds=timeout)
    x, _ = B.dispatch(x, "solo")
    x, _ = reserve_v2(x, "v2-a")
    with pytest.raises(ValueError, match="Only data-v2 training workers"):
        B.dispatch(x, "v2-a", max_workers=9)


def test_a_single_worker_job_cannot_join_v2_workers_through_max_workers():
    x, _ = reserve_v2(ledger(), "v2-a")
    x, _ = B.dispatch(x, "v2-a", max_workers=9)
    x, _ = B.reserve(x, "solo", purpose="training", run_key="fold1/main_reg/seed0", gpu="T4", timeout_seconds=3600)
    with pytest.raises(ValueError, match="Only data-v2 training workers"):
        B.dispatch(x, "solo", max_workers=9)


def test_a_training_reservation_may_run_to_modal_s_24_hour_limit_and_no_further():
    reservation = lambda seconds: B.reservation("train", purpose="training", run_key="fold1/main_reg/seed0",
                                                gpu="T4", timeout_seconds=seconds, price_verified_date="2026-11-29")
    assert reservation(86400)["timeout_seconds"] == 86400
    with pytest.raises(ValueError, match="bounded task timeout"):
        reservation(86401)


def test_failed_call_retains_full_cost_and_retry_needs_another_reservation():
    x, r = reserve(ledger())
    x, _ = B.dispatch(x, r["job_id"])
    x = B.finish(x, r["job_id"], status="failed")
    assert B.accounting(x)["accounted_usd"] == pytest.approx(0.5 + r["reserved_usd"])
    with pytest.raises(ValueError):
        B.dispatch(x, r["job_id"])
    x, retry = reserve(x, "pilot-retry")
    assert B.accounting(x)["accounted_usd"] == pytest.approx(0.5 + 2 * r["reserved_usd"])


def test_finished_job_releases_only_measured_upper_bound_and_pending_overhead():
    x, r = reserve(ledger())
    x, _ = B.dispatch(x, r["job_id"])
    x = B.finish(x, r["job_id"], status="complete", dispatch_wall_seconds=100)
    expected = 110 * r["rate_usd_per_second"] + 0.1
    assert B.accounting(x)["accounted_usd"] == pytest.approx(0.5 + expected)
    with pytest.raises(ValueError):
        B.finish(x, r["job_id"], status="complete", dispatch_wall_seconds=0)


def test_reserves_final_inference_and_contingency_before_training():
    x = ledger()
    for i in range(20):
        try:
            x, _ = reserve(x, f"train-{i}", purpose="training", timeout_seconds=3600, gpu="L4")
        except ValueError:
            break
    else:
        pytest.fail("Training exhausted the inference/contingency reserves")
    a = B.accounting(x)
    assert a["accounted_usd"] + a["future_inference_reserve_usd"] <= 27
    assert a["remaining_usd"] >= 8


def test_invalid_budget_and_negative_or_unknown_cost_fail_closed():
    x = ledger()
    x["budget_applies_across_months"] = False
    with pytest.raises(ValueError):
        reserve(x)
    x, _ = reserve(ledger())
    with pytest.raises(ValueError):
        B.finish(x, "pilot-t4", status="complete", dispatch_wall_seconds=-1)


def test_cancelled_undispatched_job_costs_zero_but_running_cancel_does_not():
    x, _ = reserve(ledger())
    assert B.accounting(B.finish(x, "pilot-t4", status="cancelled"))["accounted_usd"] == 0.5
    x, _ = B.dispatch(x, "pilot-t4")
    assert B.accounting(B.finish(x, "pilot-t4", status="cancelled"))["accounted_usd"] > 0.5
