"""Ticket 2 -- baseline simulator tests."""
from __future__ import annotations

import json
from pathlib import Path

from simulator.mission_simulator import MissionSimulator
from simulator.models import distance

SCEN = Path(__file__).resolve().parent.parent / "scenarios" / "normal.json"


def _sim():
    return MissionSimulator.from_file(SCEN)


def test_tick_count_matches_duration_over_tick():
    sim = _sim()
    ticks = list(sim.iter_baseline_ticks())
    assert len(ticks) == int(sim.duration_s / sim.tick_s) + 1


def test_baseline_tick_is_pure_function_of_t():
    sim = _sim()
    a = sim.baseline_tick(10.0).to_dict()
    b = sim.baseline_tick(10.0).to_dict()
    assert a == b  # deterministic, order-independent


def test_true_pos_moves_along_waypoints():
    sim = _sim()
    p0 = sim.baseline_tick(0.0).uav.true_pos
    p_end = sim.baseline_tick(sim.duration_s).uav.true_pos
    assert distance(p0, p_end) > 100.0  # travelled a meaningful distance
    # first waypoint is the origin
    assert abs(p0.x) < 1e-6 and abs(p0.y) < 1e-6


def test_normal_tick_fields_are_nominal():
    sim = _sim()
    for t in (0.0, 15.0, 30.0, 45.0, 60.0):
        tick = sim.baseline_tick(t)
        assert distance(tick.uav.gps_pos, tick.uav.ins_pos) < 1.0
        assert 40.0 <= tick.c2.latency_ms <= 80.0
        assert 0.0 <= tick.c2.packet_loss_window <= 0.02
        assert tick.c2.heartbeat_gap_s <= 1.0
        assert 0.0 <= tick.c2.stale_ratio <= 0.05
        assert tick.mission.approved_hash == tick.mission.current_hash
        assert tick.mission.command_source == "GCS_AUTH"


def test_run_writes_timeline(tmp_path):
    sim = _sim()
    out = tmp_path / "mission_timeline.jsonl"
    ticks = sim.run(out)
    lines = out.read_text().strip().splitlines()
    assert len(lines) == len(ticks) == sim.num_ticks()
    # every line is valid JSON with the expected top-level keys
    first = json.loads(lines[0])
    assert set(first) >= {"t", "scenario_id", "uav", "c2", "mission", "sensor", "ugv"}
