"""Ticket 7 -- DefenseAgent action-execution tests (mock-only effects)."""
from __future__ import annotations

from dataclasses import dataclass

from agents.defense_agent import DefenseAgent
from simulator.attack_injector import AttackInjector
from simulator.models import (
    UGV_HOLD,
    UGV_MOVING,
    UGV_WAITING,
    create_nominal_tick,
)


@dataclass
class FakeObs:
    scores: dict
    evidence_count: int
    triggers: list


def test_hold_ugv_sets_hold_state():
    da = DefenseAgent()
    tick = create_nominal_tick(0.0)
    da.apply_action("hold_ugv", tick)
    assert tick.ugv.state == UGV_HOLD
    assert tick.ugv.hold_reason is not None


def test_restore_verified_plan_repairs_hash():
    da = DefenseAgent()
    tick = create_nominal_tick(0.0)
    AttackInjector.apply_mission_mismatch(tick, "mission_hash_attacked", "GCS_UNAUTH")
    assert tick.mission.hash_mismatch is True
    da.apply_action("restore_verified_plan", tick)
    assert tick.mission.current_hash == tick.mission.approved_hash
    assert tick.mission.command_source == "GCS_AUTH"
    assert tick.mission.hash_mismatch is False


def test_resume_ugv_leaves_hold():
    da = DefenseAgent()
    tick = create_nominal_tick(0.0)
    da.apply_action("hold_ugv", tick)
    assert tick.ugv.state == UGV_HOLD
    da.apply_action("resume_ugv", tick)
    assert tick.ugv.state != UGV_HOLD
    assert tick.ugv.state == UGV_MOVING


def test_every_action_result_is_human_free():
    da = DefenseAgent()
    tick = create_nominal_tick(0.0)
    for action in (
        "collect_more_logs", "discard_stale_messages", "hold_ugv", "reject_mission_update",
        "restore_verified_plan", "state_resync", "switch_degraded_mode", "safe_return",
        "mission_abort", "resume_ugv",
    ):
        effect = da.apply_action(action, tick)
        assert effect["human_intervention"] is False
        assert effect["authorization"] == "AUTO_POLICY"


def test_safe_return_and_abort_are_mock_only():
    da = DefenseAgent()
    tick = create_nominal_tick(0.0)
    for action in ("safe_return", "mission_abort"):
        effect = da.apply_action(action, tick)
        assert "mock log only" in effect["note"]


def test_step_normal_tick_advances_ugv_without_hold():
    da = DefenseAgent()
    tick = create_nominal_tick(0.0)
    obs = FakeObs(
        scores={"pnt_trust": 100, "c2_resilience": 100, "route_integrity": 100,
                "sensor_consistency": 100, "mission_risk": 0},
        evidence_count=0, triggers=[],
    )
    assert tick.ugv.state == UGV_WAITING
    result = da.step(tick, obs)
    assert result["state_after"] == "NORMAL"
    assert tick.ugv.state != UGV_HOLD
