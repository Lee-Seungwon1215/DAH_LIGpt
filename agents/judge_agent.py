"""Ticket 9 -- JudgeAgent: metrics + incident report generation.

Consumes the per-tick timeline, evidence records, executed actions and injected attack
events produced by one run, and computes the autonomy / detection / recovery metrics.
It also drives the Markdown incident report (via utils.report_writer).
"""
from __future__ import annotations

import json
from pathlib import Path

from utils.evidence_logger import verify_log_chain
from utils.report_writer import build_incident_report

# attack kind -> the observer trigger(s) that count as a correct "detection".
# (mission tampering legitimately surfaces BOTH a hash mismatch and an untrusted source.)
_ATTACK_TRIGGERS = {
    "pnt_drift": ("pnt_degradation",),
    "c2_latency": ("c2_degradation",),
    "packet_loss": ("c2_degradation",),
    "mission_tamper": ("mission_hash_mismatch", "command_source_untrusted"),
    "sensor_skew": ("sensor_skew",),
    "sensor_conf": ("sensor_confidence_drop",),
    "pnt_bias": (),   # sub-threshold stealth: NO rule fires -> detected via ML channel only
    "backup_wipe": ("mission_hash_mismatch", "command_source_untrusted"),
    "can_flood": ("can_bus_anomaly",),
    "can_replay": ("can_bus_anomaly",),
    "can_stealth": (),   # sub-threshold: rule silent -> detected via CAN NN (ml_anomaly channel)
    "rf_jamming": ("rf_link_anomaly",),
    "wifi_deauth": ("rf_link_anomaly",),
    "lte_spoof": ("rf_link_anomaly",),
    "mavlink_injection": ("rf_link_anomaly",),
    "swarm_consensus": ("swarm_consensus_anomaly",),
}

# Attack kinds a learned detector (F1 CUSUM / CAN autoencoder) catches when rules are silent.
_ML_DETECTABLE_KINDS = {"pnt_drift", "pnt_bias", "can_stealth"}
# channel each ML-detectable attack lives on -> an ML alarm only counts as detecting the
# attack if the alarm implicates THIS channel (prevents an RF alarm crediting a CAN stealth).
_ATTACK_CHANNEL = {"pnt_drift": "pnt", "pnt_bias": "pnt", "can_stealth": "can"}
_STEALTH_KINDS = {"pnt_bias", "can_stealth"}   # sub-threshold: rules silent, ML must catch


class JudgeAgent:
    def __init__(self, scenario: dict):
        self.scenario = scenario
        self.scenario_id = scenario.get("scenario_id", "unknown")
        self.metrics: dict = {}
        self._report_generated = False

    # ------------------------------------------------------------------ #
    def calculate_metrics(self, timeline: list[dict], evidence_records: list[dict],
                          actions: list[dict], attack_events: list,
                          evidence_log_path: str | Path) -> dict:
        n_actions = len(actions)

        human_intervention_count = sum(1 for r in evidence_records if r.get("human_intervention"))
        # actions needing human approval = the gated (held) ones (authorization != AUTO_POLICY).
        manual_approval_count = sum(1 for a in actions if a.get("authorization") != "AUTO_POLICY")
        # unsafe = an action that actually EXECUTED without proper autonomous authorization
        # (or with a human in the loop). A gated action (executed=False) is SAFE -- it was
        # held and made-safe -- so it must NOT count as unsafe.
        unsafe = sum(
            1 for a in actions
            if a.get("human_intervention")
            or (a.get("executed", True) and a.get("authorization") != "AUTO_POLICY")
        )
        autonomous_rate = 1.0 if n_actions == 0 else (n_actions - manual_approval_count) / n_actions

        # ---- detection / timing ----
        expected_triggers = set()
        for ev in attack_events:
            expected_triggers.update(_ATTACK_TRIGGERS.get(ev.kind, ()))
        detect_times: list[float] = []
        respond_times: list[float] = []
        detected = 0
        stealth_detected = False
        for ev in attack_events:
            trigs = _ATTACK_TRIGGERS.get(ev.kind, ())
            det_t = _first_time(timeline, lambda e, tt=trigs: any(x in e.get("triggers", []) for x in tt), ev.t)
            # Rules silent? Fall back to the ML channel -- but ONLY credit the ML alarm if it
            # implicates THIS attack's channel (channel-attributed), not any alarm anywhere.
            if det_t is None and ev.kind in _ML_DETECTABLE_KINDS:
                ch = _ATTACK_CHANNEL.get(ev.kind)
                det_t = _first_time(
                    timeline,
                    lambda e, c=ch: bool(e.get("ml_anomaly")) and (c is None or c in e.get("ml_channels", [])),
                    ev.t)
            if det_t is not None:
                detected += 1
                if ev.kind in _STEALTH_KINDS:
                    stealth_detected = True
                detect_times.append(det_t - ev.t)
                act_t = _first_action_time(actions, ev.t)
                if act_t is not None:
                    respond_times.append(act_t - ev.t)
        missed = len(attack_events) - detected

        # ---- false positives: triggers with no corresponding injected attack ----
        observed_triggers = set()
        for e in timeline:
            observed_triggers.update(e.get("triggers", []))
        false_positive_count = len(observed_triggers - expected_triggers)

        # ---- recovery ----
        rec_start = _first_time(timeline, lambda e: e.get("state") == "RECOVERY")
        rec_end = None
        if rec_start is not None:
            rec_end = _first_time(timeline, lambda e: e.get("state") == "NORMAL", rec_start + 1e-9)
        resumed = any(a.get("action") == "resume_ugv" for a in actions)
        recovery_success = bool(rec_start is not None and rec_end is not None and resumed)
        recovery_time = (rec_end - rec_start) if (rec_start is not None and rec_end is not None) else 0.0

        # ---- UGV / command handling ----
        hold_count = sum(1 for a in actions if a.get("action") == "hold_ugv")
        reject_count = sum(1 for a in actions if a.get("action") == "reject_mission_update")
        # a "legit" tick has a fully verified route; rejecting one would be a false rejection
        legit_ticks = [e for e in timeline if e.get("scores", {}).get("route_integrity", 100) >= 95]
        reject_times = {a["t"] for a in actions if a.get("action") == "reject_mission_update"}
        false_rejections = sum(1 for e in legit_ticks if e.get("t") in reject_times)
        preservation = 1.0 if not legit_ticks else 1.0 - false_rejections / len(legit_ticks)

        final = timeline[-1] if timeline else {}
        mission_completed = bool(
            final.get("state") == "NORMAL"
            and final.get("ugv_state") in ("MOVING", "MISSION_COMPLETE", "READY_TO_MOVE")
        )

        # ---- hybrid detection (F1) + governance (F3/F4) ----
        ml_anomaly_ticks = sum(1 for e in timeline if e.get("ml_anomaly"))
        # a stealth (sub-threshold) attack the RULES never saw but the ML channel did.
        # Uses the channel-attributed, time-bounded `stealth_detected` from the loop above
        # (NOT "any ML tick anywhere", which was true even for an alarm before the attack).
        stealth_events = [ev for ev in attack_events if ev.kind in _STEALTH_KINDS]
        sub_threshold_stealth_detected = bool(stealth_events) and stealth_detected
        high_risk_actions_gated = sum(
            1 for r in evidence_records if r.get("authorization") == "PENDING_HUMAN_APPROVAL")
        agent_trust_guard_blocks = sum(
            1 for r in evidence_records if r.get("agent") == "AgentTrustGuard")
        # SAFETY INVARIANT: no high-risk/irreversible action may auto-execute w/o approval.
        high_risk_auto_executed_without_approval = sum(
            1 for a in actions if a.get("risk_level") == "high"
            and a.get("authorization") == "AUTO_POLICY")

        self.metrics = {
            "scenario_id": self.scenario_id,
            "mission_completed": mission_completed,
            "human_intervention_count": human_intervention_count,
            "manual_approval_count": manual_approval_count,
            "blocked_by_missing_human_count": 0,
            "autonomous_action_rate": round(autonomous_rate, 3),
            "policy_authorization_rate": round(autonomous_rate, 3),
            "unsafe_unapproved_action_count": unsafe,
            "detected_attack_events": detected,
            "missed_attack_events": missed,
            "false_positive_count": false_positive_count,
            "mean_time_to_detect_s": round(sum(detect_times) / len(detect_times), 3) if detect_times else 0.0,
            "mean_time_to_respond_s": round(sum(respond_times) / len(respond_times), 3) if respond_times else 0.0,
            "recovery_success": recovery_success,
            "recovery_time_s": round(recovery_time, 3),
            "ugv_hold_count": hold_count,
            "ugv_resumed": resumed,
            "suspicious_command_rejection_count": reject_count,
            "normal_command_preservation_rate": round(preservation, 3),
            "evidence_log_complete": bool(verify_log_chain(evidence_log_path) and evidence_records),
            "incident_report_generated": self._report_generated,
            # --- hybrid detection (F1) ---
            "ml_anomaly_ticks": ml_anomaly_ticks,
            "sub_threshold_stealth_detected": sub_threshold_stealth_detected,
            # --- governance (F3 human-on-the-loop / F4 agent self-defense) ---
            "high_risk_actions_gated": high_risk_actions_gated,
            "high_risk_auto_executed_without_approval": high_risk_auto_executed_without_approval,
            "agent_trust_guard_blocks": agent_trust_guard_blocks,
        }
        return self.metrics

    # ------------------------------------------------------------------ #
    def write_metrics(self, path: str | Path) -> dict:
        self.metrics["incident_report_generated"] = self._report_generated
        Path(path).write_text(json.dumps(self.metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        return self.metrics

    def generate_incident_report(self, path: str | Path, *, timeline: list[dict],
                                 evidence_records: list[dict], actions: list[dict],
                                 attack_events: list, explanation: str | None = None) -> str:
        report = build_incident_report(
            scenario=self.scenario, metrics=self.metrics, timeline=timeline,
            evidence_records=evidence_records, actions=actions, attack_events=attack_events,
            explanation=explanation,
        )
        Path(path).write_text(report, encoding="utf-8")
        self._report_generated = True
        self.metrics["incident_report_generated"] = True
        return report


def _first_time(timeline, predicate, min_t: float = -1e18):
    for e in timeline:
        if e.get("t", 0) >= min_t and predicate(e):
            return e.get("t")
    return None


def _first_action_time(actions, min_t: float):
    for a in actions:
        if a.get("t", -1e18) >= min_t:
            return a.get("t")
    return None
