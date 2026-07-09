"""Ticket 10 & 11 -- end-to-end pipeline tests."""
from __future__ import annotations

import json

import run_demo


def _dedupe_states(timeline):
    out = []
    for e in timeline:
        if not out or out[-1] != e["state"]:
            out.append(e["state"])
    return out


def _is_subsequence(sub, seq):
    it = iter(seq)
    return all(x in it for x in sub)


def test_end_to_end_combined_attack_autonomous_recovery(tmp_path):
    result = run_demo.run("scenarios/combined_attack.json", results_dir=tmp_path, verbose=False)
    metrics = result["metrics"]
    states = _dedupe_states(result["timeline"])

    # required state path
    assert _is_subsequence(["NORMAL", "CAUTION", "CONSTRAINED", "RECOVERY", "NORMAL"], states)

    # UGV holds then resumes automatically
    ugv_states = [e["ugv_state"] for e in result["timeline"]]
    assert "HOLD" in ugv_states
    assert metrics["ugv_resumed"] is True
    hold_idx = ugv_states.index("HOLD")
    assert "MOVING" in ugv_states[hold_idx:]  # resumes after the hold

    # mission hash mismatch was rejected AND a verified plan restored
    actions = [a["action"] for a in result["actions"]]
    assert "reject_mission_update" in actions
    assert "restore_verified_plan" in actions
    assert "resume_ugv" in actions

    # fully autonomous
    assert metrics["human_intervention_count"] == 0
    assert metrics["manual_approval_count"] == 0
    assert metrics["blocked_by_missing_human_count"] == 0
    assert metrics["recovery_success"] is True


def test_results_files_created(tmp_path):
    run_demo.run("scenarios/combined_attack.json", results_dir=tmp_path, verbose=False)
    for name in (
        "mission_timeline.jsonl", "agent_actions.jsonl", "evidence_log.jsonl",
        "metrics.json", "incident_report.md",
    ):
        assert (tmp_path / name).is_file(), f"missing {name}"
    # evidence log is valid JSONL
    lines = (tmp_path / "evidence_log.jsonl").read_text().strip().splitlines()
    assert len(lines) > 0
    json.loads(lines[0])


def test_normal_scenario_has_no_unnecessary_hold(tmp_path):
    result = run_demo.run("scenarios/normal.json", results_dir=tmp_path, verbose=False)
    metrics = result["metrics"]
    ugv_states = [e["ugv_state"] for e in result["timeline"]]
    assert "HOLD" not in ugv_states
    assert metrics["ugv_hold_count"] == 0
    assert metrics["suspicious_command_rejection_count"] == 0
    assert metrics["normal_command_preservation_rate"] == 1.0
    assert metrics["mission_completed"] is True


def test_normal_scenario_no_high_risk_action(tmp_path):
    result = run_demo.run("scenarios/normal.json", results_dir=tmp_path, verbose=False)
    actions = [a["action"] for a in result["actions"]]
    assert "safe_return" not in actions
    assert "mission_abort" not in actions
    # states never leave the benign band
    for e in result["timeline"]:
        assert e["state"] in ("NORMAL", "CAUTION")
