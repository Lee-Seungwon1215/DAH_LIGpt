"""Ticket 6 -- PolicyEngine tests (deterministic, no human in the loop)."""
from __future__ import annotations

from pathlib import Path

from agents.defense_agent import PolicyEngine
from simulator.attack_injector import AttackInjector
from simulator.models import create_nominal_tick

POLICY_DIR = Path(__file__).resolve().parent.parent / "policy"


def _engine():
    return PolicyEngine()


def test_no_human_approval_state_in_policy_yaml():
    text = (POLICY_DIR / "state_machine.yaml").read_text() + (POLICY_DIR / "action_allowlist.yaml").read_text()
    for banned in ("APPROVAL_REQUIRED", "PENDING_HUMAN_APPROVAL", "wait_for_operator",
                   "manual_override_required: true", "approval_required: true"):
        assert banned not in text
    # states list must not contain an approval state
    eng = _engine()
    assert "APPROVAL_REQUIRED" not in eng.states


def test_mission_hash_mismatch_selects_reject_or_restore():
    tick = create_nominal_tick(0.0)
    AttackInjector.apply_mission_mismatch(tick, "mission_hash_attacked", "GCS_UNAUTH")
    scores = {"pnt_trust": 90, "c2_resilience": 90, "route_integrity": 25,
              "sensor_consistency": 95, "mission_risk": 70, "evidence_count": 2}
    decision = _engine().decide_state_and_action("NORMAL", scores, tick)
    assert decision.new_state == "RECOVERY"
    assert "reject_mission_update" in decision.actions
    assert "restore_verified_plan" in decision.actions


def test_recovery_mitigates_second_wave_channel_attack():
    """A second-wave CAN/RF/swarm attack arriving DURING recovery must still get targeted
    mitigation (isolate/hop/quarantine), not just be held by the recovery catch-all."""
    eng = _engine()
    tick = create_nominal_tick(0.0)
    base = {"pnt_trust": 100, "c2_resilience": 100, "route_integrity": 100,
            "sensor_consistency": 100, "bus_integrity": 100, "link_security": 100,
            "swarm_integrity": 100, "mission_risk": 50, "evidence_count": 1,
            "subsystem_evidence_count": 1}
    for key, action in (("bus_integrity", "isolate_can_segment"),
                        ("link_security", "switch_frequency"),
                        ("swarm_integrity", "isolate_swarm_node")):
        scores = dict(base, **{key: 30})
        dec = eng.decide_state_and_action("RECOVERY", scores, tick)
        assert action in dec.actions, (key, dec.policy_rule, dec.actions)


def test_pnt_and_c2_degraded_selects_hold_ugv():
    tick = create_nominal_tick(0.0)
    scores = {"pnt_trust": 70, "c2_resilience": 60, "route_integrity": 100,
              "sensor_consistency": 100, "mission_risk": 60,
              "evidence_count": 3, "subsystem_evidence_count": 2}  # PNT + C2 = 2 subsystems
    decision = _engine().decide_state_and_action("CAUTION", scores, tick)
    assert decision.new_state == "CONSTRAINED"
    assert "hold_ugv" in decision.actions


def test_high_risk_authorizes_without_human_wait():
    eng = _engine()
    ctx = eng.build_context(
        "CONSTRAINED",
        {"pnt_trust": 20, "c2_resilience": 30, "route_integrity": 55,
         "sensor_consistency": 40, "mission_risk": 95, "evidence_count": 4},
        create_nominal_tick(0.0),
    )
    decision = eng.authorize("safe_return", ctx)
    assert decision.human_intervention is False
    assert decision.authorization == "AUTO_POLICY"
    # either safe_return is authorized, or a fallback action is chosen -- never a human wait
    assert decision.selected_action in eng.actions_spec


def test_fallback_is_auto_selected_when_threshold_unmet():
    eng = _engine()
    # resume_ugv requires a 15s stable window etc.; with nothing stable it must fall back.
    ctx = eng.build_context(
        "RECOVERY",
        {"pnt_trust": 50, "c2_resilience": 50, "route_integrity": 50,
         "sensor_consistency": 50, "mission_risk": 60, "evidence_count": 2},
        create_nominal_tick(0.0),
    )
    decision = eng.authorize("resume_ugv", ctx)
    assert decision.fallback_used is True
    assert decision.selected_action != "resume_ugv"
    assert decision.human_intervention is False


def test_all_authorizations_are_human_free():
    eng = _engine()
    ctx = eng.build_context(
        "NORMAL",
        {"pnt_trust": 100, "c2_resilience": 100, "route_integrity": 100,
         "sensor_consistency": 100, "mission_risk": 0, "evidence_count": 0},
        create_nominal_tick(0.0),
    )
    for action in eng.actions_spec:
        decision = eng.authorize(action, ctx)
        assert decision.human_intervention is False
        assert decision.authorization == "AUTO_POLICY"


def test_unlisted_action_is_not_allowed_but_still_human_free():
    eng = _engine()
    ctx = eng.build_context("NORMAL", {"mission_risk": 0}, create_nominal_tick(0.0))
    decision = eng.authorize("launch_missile", ctx)  # not in allowlist
    assert decision.allowed is False
    assert decision.human_intervention is False
    assert decision.selected_action in eng.actions_spec
