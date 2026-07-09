"""Ticket 12 -- sensor timestamp/confidence skew extension."""
from __future__ import annotations

import run_demo
from scoring.mission_impact import compute_mission_risk
from scoring.sensor_consistency import compute_sensor_consistency
from simulator.attack_injector import AttackInjector
from simulator.models import UGV_MOVING, create_nominal_tick


def test_timestamp_skew_lowers_sensor_consistency():
    tick = create_nominal_tick(0.0)
    base = compute_sensor_consistency(tick).score
    AttackInjector.apply_sensor_timestamp_skew(tick, 900.0, 1.0)
    skewed = compute_sensor_consistency(tick).score
    assert skewed < base
    assert skewed < 80


def test_confidence_drop_lowers_sensor_consistency():
    tick = create_nominal_tick(0.0)
    base = compute_sensor_consistency(tick).score
    AttackInjector.apply_sensor_confidence_drop(tick, 0.45, 1.0)
    dropped = compute_sensor_consistency(tick).score
    assert dropped < base


def test_pnt_and_sensor_together_raise_mission_risk_more():
    # sensor alone
    risk_sensor_only = compute_mission_risk(95, 95, 100, 70, UGV_MOVING).score
    # pnt + sensor together (coupling penalty should apply)
    risk_both = compute_mission_risk(70, 95, 100, 70, UGV_MOVING).score
    assert risk_both > risk_sensor_only
    assert risk_both >= (100 - 70) + 10  # base + PNT/sensor coupling


def test_sensor_skew_scenario_runs(tmp_path):
    result = run_demo.run("scenarios/sensor_skew.json", results_dir=tmp_path, verbose=False)
    metrics = result["metrics"]
    assert metrics["human_intervention_count"] == 0
    # sensor skew is detected as an attack
    triggers = set()
    for e in result["timeline"]:
        triggers.update(e["triggers"])
    assert "sensor_skew" in triggers
    assert (tmp_path / "metrics.json").is_file()
