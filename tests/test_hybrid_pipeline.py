"""End-to-end tests for the hybrid detection (F1) + agent self-defense (F4) wiring."""
from __future__ import annotations

import run_demo


def test_stealth_scenario_detected_by_ml_not_rules(tmp_path):
    result = run_demo.run("scenarios/stealth_pnt_drift.json", results_dir=tmp_path, verbose=False)
    m = result["metrics"]
    # the sub-threshold attack is caught by the ML channel, with no rule false positives
    assert m["sub_threshold_stealth_detected"] is True
    assert m["ml_anomaly_ticks"] > 0
    assert m["missed_attack_events"] == 0
    assert m["false_positive_count"] == 0
    # no rule-based PNT trigger ever appears (it was sub-threshold by construction)
    all_triggers = {trig for e in result["timeline"] for trig in e["triggers"]}
    assert "pnt_degradation" not in all_triggers


def test_normal_scenario_no_ml_false_alarms(tmp_path):
    result = run_demo.run("scenarios/normal.json", results_dir=tmp_path, verbose=False)
    assert result["metrics"]["ml_anomaly_ticks"] == 0


def test_agent_trust_guard_blocks_untrusted_mission_update(tmp_path):
    # combined_attack injects a GCS_UNAUTH mission tamper -> the guard must screen it
    result = run_demo.run("scenarios/combined_attack.json", results_dir=tmp_path, verbose=False)
    assert result["metrics"]["agent_trust_guard_blocks"] >= 1


def test_ml_channel_does_not_break_combined_recovery(tmp_path):
    # regression: the ML channel must not perturb the deterministic recovery path
    result = run_demo.run("scenarios/combined_attack.json", results_dir=tmp_path, verbose=False)
    m = result["metrics"]
    assert m["recovery_success"] is True
    assert m["false_positive_count"] == 0
    assert m["high_risk_auto_executed_without_approval"] == 0


def test_unrecoverable_tamper_escalates_not_livelocks(tmp_path):
    """G1/G5 fix: a tamper with no restorable backup must NOT loop forever in RECOVERY.

    It escalates to a governed mission_abort (previously-dead action, G5), which F3
    gates for operator approval + makes-safe with HOLD -- never auto-executes.
    """
    result = run_demo.run("scenarios/unrecoverable_tamper.json", results_dir=tmp_path, verbose=False)
    m = result["metrics"]
    states = [e["state"] for e in result["timeline"]]
    # escalated out of the RECOVERY livelock into a governed DEGRADED hold
    assert result["timeline"][-1]["state"] == "DEGRADED"
    # mission_abort is exercised end-to-end AND gated (never auto-executed)
    assert m["high_risk_actions_gated"] >= 1
    assert m["high_risk_auto_executed_without_approval"] == 0
    # mission_abort may appear as a GATED record (executed=False) but must never EXECUTE
    assert "mission_abort" not in [a["action"] for a in result["actions"] if a.get("executed", True)]
