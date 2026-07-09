"""Tickets 6 & 7 -- deterministic PolicyEngine + DefenseAgent.

PolicyEngine (Ticket 6):
  * loads policy/state_machine.yaml + policy/action_allowlist.yaml
  * decide_state_and_action(...) -> StateDecision   (which rule fired, next state, actions)
  * authorize(action, context) -> PolicyDecision     (allowlist + threshold, else fallback)
  * NEVER waits for a human. Every decision is authorization='AUTO_POLICY',
    human_intervention=False. If a threshold is unmet it auto-selects a fallback action.

DefenseAgent (Ticket 7):
  * keeps the current state + UGV lifecycle
  * apply_action(...) mutates ONLY MissionTick fields (no real vehicle control)
  * step(...) runs observe->decide->authorize->apply and produces evidence records
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from simulator.models import (
    MissionTick,
    UGV_HOLD,
    UGV_MISSION_COMPLETE,
    UGV_MOVING,
    UGV_READY_TO_MOVE,
    UGV_REROUTING,
    UGV_WAITING,
)

POLICY_DIR = Path(__file__).resolve().parent.parent / "policy"
AUTHZ = "AUTO_POLICY"

# actions we consider "one-shot" per state episode (avoid evidence-log spam)
_ALL_ACTIONS = (
    "collect_more_logs", "discard_stale_messages", "hold_ugv", "reject_mission_update",
    "restore_verified_plan", "state_resync", "switch_degraded_mode", "safe_return",
    "mission_abort", "resume_ugv",
)


# --------------------------------------------------------------------------- #
#  Decision value objects
# --------------------------------------------------------------------------- #
@dataclass
class PolicyDecision:
    allowed: bool
    requested_action: str
    selected_action: str
    fallback_used: bool
    policy_rule: str
    reason: str = ""
    risk_level: str = "low"
    authorization: str = AUTHZ
    human_intervention: bool = False

    def to_dict(self) -> dict:
        return {
            "allowed": self.allowed,
            "requested_action": self.requested_action,
            "selected_action": self.selected_action,
            "fallback_used": self.fallback_used,
            "policy_rule": self.policy_rule,
            "reason": self.reason,
            "risk_level": self.risk_level,
            "authorization": self.authorization,
            "human_intervention": self.human_intervention,
        }


@dataclass
class StateDecision:
    new_state: str
    actions: list[str]
    policy_rule: str
    context: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
#  PolicyEngine
# --------------------------------------------------------------------------- #
class PolicyEngine:
    def __init__(self, state_machine_path: Path | None = None, allowlist_path: Path | None = None):
        sm_path = Path(state_machine_path or POLICY_DIR / "state_machine.yaml")
        al_path = Path(allowlist_path or POLICY_DIR / "action_allowlist.yaml")
        self.state_machine = yaml.safe_load(sm_path.read_text(encoding="utf-8"))
        self.allowlist = yaml.safe_load(al_path.read_text(encoding="utf-8"))
        self.transitions = self.state_machine.get("transitions", [])
        self.states = self.state_machine.get("states", [])
        self.actions_spec = self.allowlist.get("actions", {})

    # ---- predicate evaluation -------------------------------------------- #
    @staticmethod
    def _eval_predicate(key: str, val, ctx: dict) -> bool:
        if key.endswith("_at_least"):
            return ctx.get(key[: -len("_at_least")], 0) >= val
        if key.endswith("_below"):
            return ctx.get(key[: -len("_below")], 100) < val
        return bool(ctx.get(key, False)) == bool(val)

    def _eval_group(self, item: dict, ctx: dict) -> bool:
        return all(self._eval_predicate(k, v, ctx) for k, v in item.items())

    def _eval_conditions(self, cond, ctx: dict) -> bool:
        if not cond:
            return True
        if "any" in cond:
            return any(self._eval_group(it, ctx) for it in cond["any"])
        if "all" in cond:
            return all(self._eval_group(it, ctx) for it in cond["all"])
        return self._eval_group(cond, ctx)

    # ---- context builder -------------------------------------------------- #
    def build_context(self, current_state: str, scores: dict, tick: MissionTick,
                      history: dict | None = None, ml_anomaly: bool = False) -> dict:
        history = history or {}
        pnt = float(scores.get("pnt_trust", 100))
        c2 = float(scores.get("c2_resilience", 100))
        route = float(scores.get("route_integrity", 100))
        sensor = float(scores.get("sensor_consistency", 100))
        bus = float(scores.get("bus_integrity", 100))
        link = float(scores.get("link_security", 100))
        swarm = float(scores.get("swarm_integrity", 100))
        risk = float(scores.get("mission_risk", 0))
        m = tick.mission
        hash_mismatch = m.hash_mismatch
        source_untrusted = m.command_source_untrusted
        geofence = m.geofence_violation_predicted
        return {
            "pnt_trust": pnt,
            "c2_resilience": c2,
            "route_integrity": route,
            "sensor_consistency": sensor,
            "bus_integrity": bus,
            "link_security": link,
            "swarm_integrity": swarm,
            "mission_risk": risk,
            "any_score": min(pnt, c2, route, sensor, bus, link, swarm),
            "evidence_count": int(scores.get("evidence_count", 0)),
            "subsystem_evidence_count": int(scores.get("subsystem_evidence_count", 0)),
            "stable_window_seconds": float(history.get("stable_window_seconds", 0)),
            "mission_hash_mismatch": hash_mismatch,
            "command_source_untrusted": source_untrusted,
            "waypoint_geofence_violation_predicted": geofence,
            "any_route_tamper": bool(hash_mismatch or source_untrusted or geofence),
            "last_verified_plan_available": m.last_verified_plan_available,
            "current_plan_hash_invalid": hash_mismatch,
            "current_plan_hash_verified": (not hash_mismatch) and (not source_untrusted),
            "heartbeat_recovered": tick.c2.heartbeat_gap_s < 1.5,
            "safer_than_continuation": risk >= 60,
            "verified_plan_restore_failed": False,  # restore always succeeds in the mock
            "ml_anomaly_flagged": bool(ml_anomaly),  # F1 advisory channel (never authorises high-risk)
            "current_state": current_state,
        }

    # ---- state decision --------------------------------------------------- #
    def decide_state_and_action(self, current_state: str, scores: dict, tick: MissionTick,
                                history: dict | None = None, ml_anomaly: bool = False) -> StateDecision:
        ctx = self.build_context(current_state, scores, tick, history, ml_anomaly)
        for rule in self.transitions:
            if current_state not in rule.get("from", []):
                continue
            if self._eval_conditions(rule.get("when"), ctx):
                return StateDecision(
                    new_state=rule["to"],
                    actions=list(rule.get("actions", [])),
                    policy_rule=rule["id"],
                    context=ctx,
                )
        return StateDecision(current_state, [], "NOMINAL", ctx)

    # ---- action authorization -------------------------------------------- #
    def select_fallback(self, action: str, context: dict) -> str:
        return self.actions_spec.get(action, {}).get("fallback", "collect_more_logs")

    def requires_human_approval(self, action: str) -> bool:
        """F3 -- high-risk / irreversible actions are human-on-the-loop gated.

        Aligns with the DoD 'Governable' AI principle and a reversibility-based
        authority split (reversible actions auto; irreversible/high-impact gated).
        NOTE: this is a governability best-practice, NOT a legal mandate -- binding
        human-control norms (DoDD 3000.09) apply to *lethal* force, not non-lethal
        cyber detect->block->recover. Approval is expressed via the allowlist's
        ``requires_approval`` flag (default: risk_level == 'high').
        """
        spec = self.actions_spec.get(action, {})
        if "requires_approval" in spec:
            return bool(spec["requires_approval"])
        return spec.get("risk_level") == "high"

    def authorize(self, action: str, context: dict, policy_rule: str = "",
                  _depth: int = 0) -> PolicyDecision:
        spec = self.actions_spec.get(action)
        if spec is None:
            return PolicyDecision(
                allowed=False, requested_action=action, selected_action="collect_more_logs",
                fallback_used=True, policy_rule=policy_rule or "NOT_IN_ALLOWLIST",
                reason=f"{action} is not in the action allowlist",
            )
        if self._eval_conditions(spec.get("require"), context):
            return PolicyDecision(
                allowed=True, requested_action=action, selected_action=action,
                fallback_used=False, policy_rule=policy_rule or action.upper(),
                reason="policy threshold satisfied", risk_level=spec.get("risk_level", "low"),
            )
        # threshold not met -> auto-select fallback (never ask a human)
        fb = self.select_fallback(action, context)
        if fb == action or _depth > 5:
            return PolicyDecision(
                allowed=False, requested_action=action, selected_action="collect_more_logs",
                fallback_used=True, policy_rule=policy_rule or "FALLBACK_GUARD",
                reason=f"{action} threshold not met; fallback guard -> collect_more_logs",
            )
        fb_decision = self.authorize(fb, context, policy_rule=policy_rule, _depth=_depth + 1)
        return PolicyDecision(
            allowed=fb_decision.allowed, requested_action=action,
            selected_action=fb_decision.selected_action, fallback_used=True,
            policy_rule=fb_decision.policy_rule,
            reason=f"{action} threshold not met -> fallback {fb_decision.selected_action}",
            risk_level=spec.get("risk_level", "low"),
        )


# --------------------------------------------------------------------------- #
#  DefenseAgent
# --------------------------------------------------------------------------- #
class DefenseAgent:
    def __init__(self, policy_engine: PolicyEngine | None = None, *, tick_s: float = 1.0,
                 approval_fn=None):
        self.policy = policy_engine or PolicyEngine()
        self.tick_s = tick_s
        self.state = "NORMAL"
        self._ugv_state = UGV_WAITING
        self._hold_reason: str | None = None
        self._stable_ticks = 0
        self._episode_actions: set[str] = set()
        self.hold_count = 0
        self.resume_count = 0
        self.reject_count = 0
        self.restore_count = 0
        # F3 human-on-the-loop: called for high-risk actions; returns True to approve.
        # Default DENIES auto-execution (no operator wired) so high-risk actions are
        # gated + made-safe rather than executed unilaterally. A real deployment wires
        # an operator console here. Reversible low/medium actions never reach this.
        self._approval_fn = approval_fn or (lambda action, context: False)
        self.gated_high_risk_count = 0

    # ---- UGV benign progression ------------------------------------------ #
    def _advance_ugv_when_nominal(self) -> None:
        if self._ugv_state == UGV_WAITING:
            self._ugv_state = UGV_READY_TO_MOVE
        elif self._ugv_state == UGV_READY_TO_MOVE:
            self._ugv_state = UGV_MOVING

    # ---- action effects (mock-only mutations) ---------------------------- #
    def apply_action(self, action: str, tick: MissionTick) -> dict:
        """Apply one authorized action's effect to the tick. Returns an effect dict.

        Effects mutate ONLY internal fields -- no real vehicle/RF/network control.
        """
        effect: dict = {"action": action, "authorization": AUTHZ, "human_intervention": False}

        if action == "collect_more_logs":
            effect["note"] = "gathering additional evidence; no state change forced"

        elif action == "discard_stale_messages":
            tick.c2.stale_ratio = max(0.0, tick.c2.stale_ratio * 0.3)
            effect["note"] = "dropped stale C2 messages (simulated cleanup)"

        elif action == "hold_ugv":
            self._ugv_state = UGV_HOLD
            self._hold_reason = "mission_risk_elevated"
            tick.ugv.state = UGV_HOLD
            tick.ugv.hold_reason = self._hold_reason
            self.hold_count += 1
            effect["note"] = "UGV commanded to HOLD"

        elif action == "reject_mission_update":
            # Refuse the tampered update. Does NOT itself restore the hash.
            self.reject_count += 1
            effect["note"] = "rejected unverified mission update"
            effect["rejected_hash"] = tick.mission.current_hash

        elif action == "restore_verified_plan":
            tick.mission.current_hash = tick.mission.approved_hash
            tick.mission.command_source = "GCS_AUTH"
            tick.mission.geofence_violation_predicted = False
            tick.mission.waypoint_sequence_valid = True
            self.restore_count += 1
            effect["note"] = "restored last verified mission plan"

        elif action == "state_resync":
            tick.c2.sequence_gap_count = 0
            tick.c2.stale_ratio = max(0.0, tick.c2.stale_ratio * 0.3)
            effect["note"] = "resynchronised C2 sequence / cleared stale window"

        elif action == "switch_degraded_mode":
            self._ugv_state = UGV_REROUTING
            self._hold_reason = "degraded_mode"
            tick.ugv.state = UGV_REROUTING
            tick.ugv.hold_reason = self._hold_reason
            effect["note"] = "switched to degraded operating mode"

        elif action == "safe_return":
            effect["note"] = "safe return commanded (mock log only; no real vehicle control)"

        elif action == "mission_abort":
            effect["note"] = "mission abort commanded (mock log only; no real vehicle control)"

        elif action == "isolate_can_segment":
            # S1: drop the compromised CAN segment; SecOC re-established (mock cleanup)
            tick.can.unknown_id_count = 0
            tick.can.replay_suspected = False
            tick.can.secoc_valid = True
            tick.can.min_iat_ms = max(tick.can.min_iat_ms, 10.0)
            self._ugv_state = UGV_HOLD
            self._hold_reason = "can_bus_isolation"
            tick.ugv.state = UGV_HOLD
            tick.ugv.hold_reason = self._hold_reason
            self.hold_count += 1
            effect["note"] = "isolated compromised CAN segment; UGV held (mock cleanup)"

        elif action == "switch_frequency":
            # S3: frequency hop away from the jammer / rogue AP (mock)
            tick.link.rssi_dbm = -60.0
            tick.link.noise_floor_dbm = -95.0
            tick.link.deauth_rate_hz = 0.0
            tick.link.rogue_ap_suspected = False
            effect["note"] = "hopped to a clean frequency / re-associated (simulated)"

        elif action == "isolate_swarm_node":
            # S3: quarantine the rogue node(s) to restore BFT consensus (mock)
            if tick.swarm is not None:
                tick.swarm.quarantined_node_count += tick.swarm.rogue_node_count
                tick.swarm.rogue_node_count = 0
                tick.swarm.consensus_agreement = 1.0
            effect["note"] = "quarantined rogue swarm node(s); consensus restored (simulated)"

        elif action == "resume_ugv":
            self._ugv_state = UGV_MOVING
            self._hold_reason = None
            tick.ugv.state = UGV_MOVING
            tick.ugv.hold_reason = None
            self.resume_count += 1
            effect["note"] = "UGV resumed automatically"

        else:
            effect["note"] = f"unknown action {action} ignored"

        return effect

    # ---- one tick of the Blue loop --------------------------------------- #
    def step(self, tick: MissionTick, observation, *, is_last: bool = False) -> dict:
        """Run observe->decide->authorize->apply for one tick.

        `observation` must expose .scores (dict incl mission_risk), .evidence_count,
        .triggers. Returns a summary dict with executed actions (evidence-ready).
        """
        state_before = self.state
        scores = dict(observation.scores)
        scores["evidence_count"] = observation.evidence_count
        scores["subsystem_evidence_count"] = getattr(observation, "subsystem_evidence_count", 0)
        ml = getattr(observation, "ml_anomaly", None)
        ml_flagged = bool(ml and ml.get("is_anomaly"))

        # carry UGV lifecycle across ticks (baseline always resets it to WAITING)
        tick.ugv.state = self._ugv_state
        tick.ugv.hold_reason = self._hold_reason

        # stable-window tracking (for RECOVERY -> NORMAL)
        healthy = (
            scores.get("pnt_trust", 0) >= 85
            and scores.get("c2_resilience", 0) >= 85
            and scores.get("route_integrity", 0) >= 95
            and scores.get("bus_integrity", 100) >= 85
            and scores.get("link_security", 100) >= 85
            and scores.get("swarm_integrity", 100) >= 85
            and not tick.mission.hash_mismatch
            and not tick.mission.command_source_untrusted
        )
        self._stable_ticks = self._stable_ticks + 1 if healthy else 0
        history = {"stable_window_seconds": self._stable_ticks * self.tick_s}

        decision = self.policy.decide_state_and_action(self.state, scores, tick, history,
                                                       ml_anomaly=ml_flagged)
        is_transition = decision.new_state != self.state
        if is_transition:
            self._episode_actions = set()

        executed: list[dict] = []
        gated: list[dict] = []
        for action in decision.actions:
            # de-dupe repeated maintenance actions inside the same state episode
            if not is_transition and action in self._episode_actions:
                continue
            # don't re-hold (or re-count) a UGV that is already held / rerouting
            if action == "hold_ugv" and self._ugv_state in (UGV_HOLD, UGV_REROUTING):
                self._episode_actions.add(action)
                continue
            pol = self.policy.authorize(action, decision.context, policy_rule=decision.policy_rule)
            selected = pol.selected_action

            # F3 human-on-the-loop gate: a high-risk/irreversible action is NOT
            # auto-executed. Record it as pending approval and make-safe with a
            # reversible HOLD meanwhile (governable posture, not a legal mandate).
            if self.policy.requires_human_approval(selected) and not self._approval_fn(selected, decision.context):
                self.gated_high_risk_count += 1
                self._episode_actions.add(action)
                self._episode_actions.add(selected)
                make_safe = self.apply_action("hold_ugv", tick)
                gated.append({
                    "gated_action": selected,
                    "requested_action": pol.requested_action,
                    "risk_level": pol.risk_level,
                    "policy_rule": decision.policy_rule,
                    "authorization": "PENDING_HUMAN_APPROVAL",
                    "human_intervention_required": True,
                    "make_safe_action": "hold_ugv",
                    "effect": make_safe,
                    "reason": f"{selected} is high-risk/irreversible; held for operator approval",
                })
                continue

            effect = self.apply_action(selected, tick)
            self._episode_actions.add(action)
            self._episode_actions.add(selected)
            executed.append({
                "action": selected,
                "requested_action": pol.requested_action,
                "fallback_used": pol.fallback_used,
                "policy_rule": decision.policy_rule,
                "risk_level": pol.risk_level,
                "authorization": AUTHZ,
                "human_intervention": False,
                "effect": effect,
            })

        # benign mission progression while nominal and unheld
        if decision.new_state == "NORMAL" and self._ugv_state in (UGV_WAITING, UGV_READY_TO_MOVE):
            self._advance_ugv_when_nominal()
        if is_last and decision.new_state == "NORMAL" and self._ugv_state == UGV_MOVING:
            self._ugv_state = UGV_MISSION_COMPLETE

        self.state = decision.new_state
        # reflect final UGV state on the tick
        tick.ugv.state = self._ugv_state
        tick.ugv.hold_reason = self._hold_reason

        return {
            "state_before": state_before,
            "state_after": self.state,
            "policy_rule": decision.policy_rule,
            "executed_actions": executed,
            "gated_actions": gated,
            "ml_flagged": ml_flagged,
            "scores": scores,
            "stable_window_seconds": history["stable_window_seconds"],
        }
