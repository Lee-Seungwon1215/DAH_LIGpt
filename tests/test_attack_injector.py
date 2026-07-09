"""Ticket 3 -- attack injector / RedAgent tests.

Every assertion checks that attacks are (a) observable in MissionTick fields and
(b) leave ground truth (true_pos) untouched -- i.e. purely mock state mutation.
"""
from __future__ import annotations

from pathlib import Path

from agents.red_agent import RedAgent
from simulator.attack_injector import MOCK_NOTE
from simulator.mission_simulator import MissionSimulator
from simulator.models import distance

SCEN_DIR = Path(__file__).resolve().parent.parent / "scenarios"


def _run_to(scenario_file: str, target_t: float):
    """Drive baseline+RedAgent from t=0..target_t; return (tick_at_target, sim, red)."""
    sim = MissionSimulator.from_file(SCEN_DIR / scenario_file)
    red = RedAgent.from_scenario(sim.scenario)
    last = None
    t = 0.0
    while t <= target_t + 1e-9:
        tick = sim.baseline_tick(round(t, 6))
        red.apply(tick, round(t, 6))
        last = tick
        t += sim.tick_s
    return last, sim, red


def test_pnt_drift_increases_gps_ins_distance():
    tick, sim, _ = _run_to("pnt_degradation.json", 26.0)
    baseline = sim.baseline_tick(26.0)
    assert distance(tick.uav.gps_pos, tick.uav.ins_pos) > 5.0
    assert distance(baseline.uav.gps_pos, baseline.uav.ins_pos) < 1.0
    assert tick.uav.gps_time_offset_ms > 0.0
    assert "pnt_drift" in tick.labels


def test_pnt_drift_does_not_touch_true_pos_or_ins():
    tick, sim, _ = _run_to("pnt_degradation.json", 26.0)
    baseline = sim.baseline_tick(26.0)
    assert tick.uav.true_pos.to_dict() == baseline.uav.true_pos.to_dict()
    assert tick.uav.ins_pos.to_dict() == baseline.uav.ins_pos.to_dict()


def test_c2_latency_and_loss_increase():
    tick, _, _ = _run_to("c2_latency_loss.json", 26.0)
    assert tick.c2.latency_ms > 120.0
    assert tick.c2.packet_loss_window > 0.1
    assert tick.c2.heartbeat_gap_s > 1.5
    assert tick.c2.sequence_gap_count > 0
    assert "c2_latency" in tick.labels and "packet_loss" in tick.labels


def test_mission_mismatch_changes_current_hash():
    tick, _, _ = _run_to("waypoint_mismatch.json", 20.0)
    assert tick.mission.current_hash == "mission_hash_attacked"
    assert tick.mission.current_hash != tick.mission.approved_hash
    assert tick.mission.command_source == "GCS_UNAUTH"
    assert tick.mission.hash_mismatch is True


def test_combined_attack_true_pos_never_changes():
    sim = MissionSimulator.from_file(SCEN_DIR / "combined_attack.json")
    red = RedAgent.from_scenario(sim.scenario)
    for i in range(sim.num_ticks()):
        t = round(i * sim.tick_s, 6)
        baseline = sim.baseline_tick(t)
        tick = sim.baseline_tick(t)
        red.apply(tick, t)
        assert tick.uav.true_pos.to_dict() == baseline.uav.true_pos.to_dict()


def test_mission_tamper_cleared_by_blue_mitigation():
    sim = MissionSimulator.from_file(SCEN_DIR / "waypoint_mismatch.json")
    red = RedAgent.from_scenario(sim.scenario)
    # activate tamper
    for i in range(0, 15):
        t = float(i)
        tick = sim.baseline_tick(t)
        red.apply(tick, t)
    assert tick.mission.hash_mismatch is True
    # Blue rejects/restores -> tamper cleared on subsequent ticks
    red.notify_defense_action("restore_verified_plan")
    tick2 = sim.baseline_tick(16.0)
    red.apply(tick2, 16.0)
    assert tick2.mission.hash_mismatch is False


def test_attack_event_results_carry_mock_note():
    _, _, red = _run_to("combined_attack.json", 56.0)
    assert len(red.attack_events) == 4  # drift, latency, loss, mismatch
    for ev in red.attack_events:
        assert ev.note == MOCK_NOTE
