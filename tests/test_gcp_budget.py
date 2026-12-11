import copy

import pytest

from ml4fg import final_eval as F, final_runs as R, final_v2 as V, gcp_budget as G
from ml4fg.paths import ROOT
from test_gcp_driver import clean_ledger

PILOT_CAPS = {"main_reg": {30: 4.0, 10: 6.0}, "adaln_reg": {30: 4.0, 10: 6.0}, "xchrom_tf": {30: 0.6, 10: 0.6}}
VARIANTS = [(30, False), (30, True), (10, True)]


@pytest.fixture
def ledger():
    return clean_ledger()


def pilot_caps():
    return {f"fold1/{m}/seed0/v2-size{s}-{'deviation' if d else 'plain'}": PILOT_CAPS[m][s]
            for s, d in VARIANTS for m in PILOT_CAPS}


def plan(ledger, caps, plan_id="p1", retries=1):
    return {"plan_id": plan_id, "retries": retries, "worst_case": G.worst_case(ledger, caps, retries),
            "runs": [G.reservation(plan_id, key, hours, ledger, retries) for key, hours in caps.items()]}


def test_the_recorded_price_is_one_t4_an_n1_standard_4_and_the_100_gib_disk():
    live = F.read_json(ROOT / "results/phase7/gcp_usage.json")
    assert G.hourly_usd(live["price"]) == pytest.approx(0.35 + 0.189999 + 10 / 730) and live["cap_usd"] == 30
    assert {k: live["overheads"][k] for k in ("per_run_hours", "lost_work_hours_per_retry", "per_session_hours",
                                              "boot_hours_per_session")} == {
        "per_run_hours": 0.25, "lost_work_hours_per_retry": 0.25, "per_session_hours": 0.25,
        "boot_hours_per_session": 0.05}


def test_the_pilot_worst_case_adds_overheads_per_attempt_and_per_session(ledger):
    worst = G.worst_case(ledger, pilot_caps(), retries=1)
    assert worst["training_hours"] == pytest.approx(29.8)
    assert worst["run_overhead_hours"] == pytest.approx(9 * (0.25 * 2 + 0.25))
    assert worst["vm_hours"] == pytest.approx(36.8)
    assert worst["total_usd"] == pytest.approx(36.8 * 0.5536976301369863 + 0.25)
    assert G.worst_case(ledger, pilot_caps(), retries=0)["vm_hours"] == pytest.approx(29.8 + 9 * 0.25 + 0.25)


def test_the_credit_check_refuses_a_plan_past_the_cap(ledger):
    admitted = G.admit(ledger, plan(ledger, pilot_caps()))
    assert G.committed_usd(admitted) == pytest.approx(20.6260729)
    with pytest.raises(ValueError, match="exceeds the \\$30 cap"):
        G.admit(admitted, plan(ledger, pilot_caps(), "p2"))
    doubled = {key: 2 * hours for key, hours in pilot_caps().items()}
    with pytest.raises(ValueError, match="exceeds the \\$30 cap"):
        G.admit(ledger, plan(ledger, doubled))
    spent = ledger | {"spent_before_usd": 9.5}
    with pytest.raises(ValueError, match="exceeds the \\$30 cap"):
        G.admit(spent, plan(ledger, pilot_caps()))


def test_measured_uptime_replaces_the_worst_case_once_the_driver_has_ended(ledger):
    admitted = G.admit(ledger, plan(ledger, pilot_caps()))
    sessions = [{"started_at": "2026-12-12T00:00:00+00:00", "last_seen_at": "2026-12-12T09:30:00+00:00",
                 "ended_at": "2026-12-12T10:00:00+00:00"},
                {"started_at": "2026-12-12T12:00:00+00:00", "last_seen_at": "2026-12-12T13:00:00+00:00"}]
    partial = G.record_uptime(admitted, "p1", sessions, final=False)
    assert partial["plans"][0]["measured"]["vm_hours"] == pytest.approx(10 + 1 + 2 * 0.05)
    assert G.committed_usd(partial) == G.committed_usd(admitted)
    closed = G.record_uptime(admitted, "p1", sessions, final=True)
    assert G.committed_usd(closed) == pytest.approx(11.1 * 0.5536976301369863 + 0.25)
    with pytest.raises(ValueError, match="already closed"):
        G.record_uptime(closed, "p1", sessions, final=True)


@pytest.mark.parametrize("change, message", [
    (lambda r: r.update(reserved_usd=r["reserved_usd"] - 0.01), "omits"),
    (lambda r: r.update(provider="modal"), "identity"),
    (lambda r: r.update(status="closed"), "not available"),
    (lambda r: r.pop("price_checked"), "price check"),
])
def test_a_reservation_must_cover_its_hours_and_name_its_run(ledger, change, message):
    r = G.reservation("p1", "fold1/main_reg/seed0/v2-size30-plain", 4.0, ledger, 1)
    G.validate_reservation(r, run_key="fold1/main_reg/seed0/v2-size30-plain")
    with pytest.raises(ValueError, match="run_key"):
        G.validate_reservation(r, run_key="fold1/adaln_reg/seed0/v2-size30-plain")
    change(r)
    with pytest.raises(ValueError, match=message):
        G.validate_reservation(r)


@pytest.fixture
def frozen():
    return {"schema_version": 2, "experiment_id": "v2-fixture", "status": "frozen", "selection": V.SELECTION,
            "data": {f"size{s}/fold{k}": {"files": {}, "identity": {}} for s in V.SIZES for k in (1, 2, 3)},
            "pilot_matrix": [{"fold": 1, "model": m, "seed": 0, "variant": {"data": "v2", "size": s, "deviation": d}}
                             for s, d in VARIANTS for m in V.MODELS],
            "final_matrix": {"variant": None},
            "caps_hours": {"t4": {m: {"30": 4.0, "10": 6.0} for m in V.MODELS},
                           "mps": {m: {"30": 7.4, "10": 11.1} for m in V.MODELS}},
            "training": {"patience": 10, "data_seed": 0, "max_passes": 50, "completion_rule": "budget_allowed",
                         "source_sha256": F.source_fingerprints()}}


def test_run_one_admits_a_gcp_reservation_only_up_to_its_reserved_hours(frozen, ledger, monkeypatch):
    run = frozen["pilot_matrix"][0]
    r = G.reservation("p1", F.run_key(run), 3.0, ledger, 1)
    with pytest.raises(ValueError, match="exceeds its reservation"):
        R.run_one(frozen, run | {"resources": {"reservation": r, "max_hours": 4.0}})
    with pytest.raises(ValueError, match="run_key mismatch"):
        R.run_one(frozen, run | {"resources": {"reservation": copy.deepcopy(r) | {"run_key": "other"}, "max_hours": 3.0}})
    def loaded(*args, **kwargs):
        raise RuntimeError("past every guard")

    monkeypatch.setattr(V, "load", loaded)
    with pytest.raises(RuntimeError, match="past every guard"):
        R.run_one(frozen, run | {"resources": {"reservation": r, "max_hours": 3.0}})


def test_a_start_the_driver_never_saw_is_charged_its_boot_deadline(ledger):
    admitted = G.admit(ledger, plan(ledger, pilot_caps()))
    sessions = [{"started_at": "2026-12-12T00:00:00+00:00", "last_seen_at": "2026-12-12T01:00:00+00:00"}]
    twice = G.count_start(G.count_start(admitted, "p1"), "p1")
    assert twice["plans"][0]["starts"] == 2 and "starts" not in admitted["plans"][0]
    measured = G.record_uptime(twice, "p1", sessions, final=True)["plans"][0]["measured"]
    assert measured["vm_hours"] == pytest.approx(1 + 0.05 + (0.25 + 0.05)) and measured["unseen_starts"] == 1
    assert G.record_uptime(admitted, "p1", sessions, final=True)["plans"][0]["measured"]["vm_hours"] == pytest.approx(1.05)
