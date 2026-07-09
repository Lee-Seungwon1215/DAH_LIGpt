"""Ticket 15 -- adapter interface tests."""
from __future__ import annotations

from adapters.simulator_adapter import ActionResult, MockSimulatorAdapter
from adapters.sitl_adapter_stub import SITLAdapterStub
from simulator.models import MissionTick, UGV_HOLD


def test_mock_adapter_runs_normal_scenario():
    ad = MockSimulatorAdapter("scenarios/normal.json")
    count = 0
    while True:
        tick = ad.get_tick()
        if tick is None:
            break
        assert isinstance(tick, MissionTick)
        count += 1
    assert count == ad.sim.num_ticks()


def test_mock_adapter_runs_combined_scenario_and_applies_action():
    ad = MockSimulatorAdapter("scenarios/combined_attack.json")
    tick = ad.get_tick()
    assert isinstance(tick, MissionTick)
    result = ad.apply_defense_action("hold_ugv")
    assert isinstance(result, ActionResult)
    assert result.applied is True
    assert result.human_intervention is False
    assert tick.ugv.state == UGV_HOLD


def test_sitl_stub_constructs_without_connection():
    stub = SITLAdapterStub(endpoint="udp://127.0.0.1:14550", max_ticks=3)
    assert stub.connected is False  # no connection opened
    ticks = []
    while True:
        t = stub.get_tick()
        if t is None:
            break
        ticks.append(t)
    assert len(ticks) == 3


def test_sitl_stub_action_is_safe_stub():
    stub = SITLAdapterStub()
    result = stub.apply_defense_action("safe_return")
    assert result.applied is False
    assert result.human_intervention is False
    assert "no real vehicle control" in result.note
