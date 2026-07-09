"""Ticket 4 -- deterministic scoring tests."""
from __future__ import annotations

from scoring.c2_resilience import compute_c2_resilience
from scoring.mission_impact import compute_mission_risk
from scoring.pnt_trust import compute_pnt_trust
from scoring.route_integrity import compute_route_integrity
from scoring.sensor_consistency import compute_sensor_consistency
from simulator.attack_injector import AttackInjector
from simulator.models import UGV_MOVING, UGV_WAITING, create_nominal_tick


def _all_scores(tick, waypoints=None):
    pnt = compute_pnt_trust(tick, waypoints).score
    c2 = compute_c2_resilience(tick).score
    route = compute_route_integrity(tick).score
    sensor = compute_sensor_consistency(tick).score
    risk = compute_mission_risk(pnt, c2, route, sensor, tick.ugv.state).score
    return pnt, c2, route, sensor, risk


def test_nominal_tick_all_scores_healthy():
    tick = create_nominal_tick(0.0)
    pnt, c2, route, sensor, risk = _all_scores(tick)
    assert pnt >= 85 and c2 >= 85 and route >= 85 and sensor >= 85
    assert risk < 20


def test_scores_return_reason_lists():
    tick = create_nominal_tick(0.0)
    for result in (
        compute_pnt_trust(tick),
        compute_c2_resilience(tick),
        compute_route_integrity(tick),
        compute_sensor_consistency(tick),
    ):
        assert isinstance(result.reasons, list)
        assert isinstance(result.features, dict)


def test_pnt_drift_lowers_pnt_trust():
    tick = create_nominal_tick(0.0)
    base = compute_pnt_trust(tick).score
    AttackInjector.apply_pnt_drift(tick, 14.0)
    drifted = compute_pnt_trust(tick).score
    assert drifted < base
    assert drifted < 80


def test_c2_loss_lowers_c2_resilience():
    tick = create_nominal_tick(0.0)
    base = compute_c2_resilience(tick).score
    AttackInjector.apply_c2_latency(tick, 220.0, 1.0)
    AttackInjector.apply_packet_loss(tick, 0.18, 3.5, 1.0)
    degraded = compute_c2_resilience(tick).score
    assert degraded < base
    assert degraded < 80


def test_hash_mismatch_lowers_route_integrity_below_60():
    tick = create_nominal_tick(0.0)
    AttackInjector.apply_mission_mismatch(tick, "mission_hash_attacked", "GCS_UNAUTH")
    assert compute_route_integrity(tick).score <= 60


def test_combined_attacks_raise_mission_risk():
    tick = create_nominal_tick(0.0)
    tick.ugv.state = UGV_MOVING
    pnt0, c20, r0, s0, risk0 = _all_scores(tick)
    AttackInjector.apply_pnt_drift(tick, 14.0)
    AttackInjector.apply_c2_latency(tick, 220.0, 1.0)
    AttackInjector.apply_packet_loss(tick, 0.18, 3.5, 1.0)
    pnt1, c21, r1, s1, risk1 = _all_scores(tick)
    assert risk1 > risk0
    assert risk1 >= 45  # enough to justify a UGV hold


def test_mission_risk_coupling_penalty_applies():
    # PNT + C2 both < 75 should add a coupling penalty beyond base risk.
    risk_no_couple = compute_mission_risk(90, 90, 100, 100, UGV_WAITING).score
    risk_couple = compute_mission_risk(70, 70, 100, 100, UGV_WAITING).score
    assert risk_couple >= (100 - 70) + 10  # base 30 + coupling 10
    assert risk_no_couple < risk_couple
