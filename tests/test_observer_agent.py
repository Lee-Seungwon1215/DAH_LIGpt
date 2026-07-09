"""Ticket 8 -- ObserverAgent tests."""
from __future__ import annotations

from pathlib import Path

from agents.observer_agent import ObserverAgent
from agents.red_agent import RedAgent
from simulator.mission_simulator import MissionSimulator
from simulator.models import create_nominal_tick

SCEN_DIR = Path(__file__).resolve().parent.parent / "scenarios"


def _tick_with_attack(scenario_file: str, target_t: float):
    sim = MissionSimulator.from_file(SCEN_DIR / scenario_file)
    red = RedAgent.from_scenario(sim.scenario)
    tick = None
    t = 0.0
    while t <= target_t + 1e-9:
        tick = sim.baseline_tick(round(t, 6))
        red.apply(tick, round(t, 6))
        t += sim.tick_s
    return tick, sim


def test_normal_tick_low_evidence():
    obs = ObserverAgent().observe(create_nominal_tick(0.0))
    assert obs.evidence_count == 0
    assert obs.triggers == []
    assert obs.scores["mission_risk"] < 20


def test_pnt_drift_trigger():
    tick, sim = _tick_with_attack("pnt_degradation.json", 26.0)
    obs = ObserverAgent().observe(tick, waypoints=sim.waypoints)
    assert "pnt_degradation" in obs.triggers
    assert obs.scores["pnt_trust"] < 80


def test_c2_loss_trigger():
    tick, sim = _tick_with_attack("c2_latency_loss.json", 26.0)
    obs = ObserverAgent().observe(tick, waypoints=sim.waypoints)
    assert "c2_degradation" in obs.triggers
    assert obs.scores["c2_resilience"] < 80


def test_mission_mismatch_trigger():
    tick, sim = _tick_with_attack("waypoint_mismatch.json", 20.0)
    obs = ObserverAgent().observe(tick, waypoints=sim.waypoints)
    assert "mission_hash_mismatch" in obs.triggers
    assert obs.scores["route_integrity"] <= 60


def test_observer_takes_no_action():
    # Observing must not mutate the tick.
    tick = create_nominal_tick(0.0)
    before = tick.to_dict()
    ObserverAgent().observe(tick)
    assert tick.to_dict() == before
