"""Ticket 9 -- JudgeAgent metrics + report tests (via the full pipeline)."""
from __future__ import annotations

import json

import run_demo

SCEN = "scenarios/combined_attack.json"


def test_metrics_and_report_written(tmp_path):
    out = run_demo.run(SCEN, results_dir=tmp_path, verbose=False)
    assert (tmp_path / "metrics.json").is_file()
    assert (tmp_path / "incident_report.md").is_file()
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["incident_report_generated"] is True
    assert metrics["evidence_log_complete"] is True


def test_no_human_intervention_metrics(tmp_path):
    metrics = run_demo.run(SCEN, results_dir=tmp_path, verbose=False)["metrics"]
    assert metrics["human_intervention_count"] == 0
    assert metrics["manual_approval_count"] == 0
    assert metrics["blocked_by_missing_human_count"] == 0
    assert metrics["unsafe_unapproved_action_count"] == 0
    assert metrics["autonomous_action_rate"] == 1.0


def test_detection_and_recovery_metrics(tmp_path):
    metrics = run_demo.run(SCEN, results_dir=tmp_path, verbose=False)["metrics"]
    assert metrics["detected_attack_events"] == 4
    assert metrics["missed_attack_events"] == 0
    assert metrics["false_positive_count"] == 0
    assert metrics["recovery_success"] is True
    assert metrics["ugv_hold_count"] == 1
    assert metrics["ugv_resumed"] is True
    assert metrics["suspicious_command_rejection_count"] == 1


def test_report_has_required_sections(tmp_path):
    run_demo.run(SCEN, results_dir=tmp_path, verbose=False)
    report = (tmp_path / "incident_report.md").read_text()
    for section in (
        "Scenario Summary", "Attack Timeline", "Detection Evidence", "Policy Actions",
        "Recovery Result", "Metrics", "Human Intervention Audit", "Reproducibility",
    ):
        assert section in report
