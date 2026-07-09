"""Ticket 8 -- ObserverAgent.

Reads a MissionTick and computes all five trust scores (via the deterministic scoring
modules), an evidence_count, and a set of triggers. The Observer takes NO external
action -- it only observes and reports.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from scoring.bus_integrity import compute_bus_integrity
from scoring.c2_resilience import compute_c2_resilience
from scoring.link_security import compute_link_security
from scoring.mission_impact import compute_mission_risk
from scoring.pnt_trust import compute_pnt_trust
from scoring.route_integrity import compute_route_integrity
from scoring.sensor_consistency import compute_sensor_consistency
from scoring.swarm_integrity import compute_swarm_integrity
from simulator.models import MissionTick, Position

# evidence thresholds (Ticket 8)
PNT_EVIDENCE = 80
C2_EVIDENCE = 80
ROUTE_EVIDENCE = 80
SENSOR_EVIDENCE = 80
BUS_EVIDENCE = 80
LINK_EVIDENCE = 80
SWARM_EVIDENCE = 80
RISK_EVIDENCE = 45

SENSOR_SKEW_TRIGGER_MS = 200
SENSOR_CONF_TRIGGER = 0.6


@dataclass
class ObservationResult:
    scores: dict
    reasons: dict = field(default_factory=dict)
    features: dict = field(default_factory=dict)
    evidence_count: int = 0
    subsystem_evidence_count: int = 0   # degraded subsystems only (excludes derived mission_risk)
    triggers: list = field(default_factory=list)
    ml_anomaly: dict | None = None      # separate advisory channel (never in evidence_count)

    def to_dict(self) -> dict:
        return {
            "scores": self.scores,
            "reasons": self.reasons,
            "features": self.features,
            "evidence_count": self.evidence_count,
            "subsystem_evidence_count": self.subsystem_evidence_count,
            "triggers": list(self.triggers),
            "ml_anomaly": self.ml_anomaly,
        }


class ObserverAgent:
    def observe(self, tick: MissionTick, previous_tick: MissionTick | None = None,
                waypoints: list[Position] | None = None, detector=None) -> ObservationResult:
        """Compute the five rule-based trust scores.

        ``detector`` (optional) is a learned anomaly detector (F1). It runs as a
        SEPARATE advisory channel: its result lands in ``ml_anomaly`` and NEVER
        feeds ``evidence_count`` or the rule ``triggers``. This keeps the
        deterministic rule metrics/policy identical whether or not the detector
        is attached, so an ML false-positive can never by itself escalate a
        high-risk action (it can only ask the policy to raise CAUTION).
        """
        pnt = compute_pnt_trust(tick, waypoints)
        c2 = compute_c2_resilience(tick)
        route = compute_route_integrity(tick)
        sensor = compute_sensor_consistency(tick)
        bus = compute_bus_integrity(tick)                    # S1
        link = compute_link_security(tick)                   # S2/S3
        swarm = compute_swarm_integrity(tick)                # S3
        risk = compute_mission_risk(
            pnt.score, c2.score, route.score, sensor.score, tick.ugv.state,
            bus_integrity=bus.score, link_security=link.score, swarm_integrity=swarm.score)

        scores = {
            "pnt_trust": round(pnt.score, 2),
            "c2_resilience": round(c2.score, 2),
            "route_integrity": round(route.score, 2),
            "sensor_consistency": round(sensor.score, 2),
            "bus_integrity": round(bus.score, 2),
            "link_security": round(link.score, 2),
            "swarm_integrity": round(swarm.score, 2),
            "mission_risk": round(risk.score, 2),
        }

        has_swarm = tick.swarm is not None
        # subsystem_evidence_count = number of INDEPENDENT degraded subsystems only.
        subsystem_evidence_count = sum([
            pnt.score < PNT_EVIDENCE,
            c2.score < C2_EVIDENCE,
            route.score < ROUTE_EVIDENCE,
            sensor.score < SENSOR_EVIDENCE,
            bus.score < BUS_EVIDENCE,
            link.score < LINK_EVIDENCE,
            has_swarm and swarm.score < SWARM_EVIDENCE,
        ])
        # evidence_count additionally counts elevated mission_risk (kept for the actions
        # whose require: thresholds were calibrated with it). NOTE: mission_risk is derived
        # from the subsystem scores, so MULTI_EVIDENCE_RISK uses subsystem_evidence_count
        # (above) to require two genuinely INDEPENDENT subsystems, not one + its own risk.
        evidence_count = subsystem_evidence_count + int(risk.score >= RISK_EVIDENCE)

        triggers: list[str] = []
        if pnt.score < PNT_EVIDENCE:
            triggers.append("pnt_degradation")
        if c2.score < C2_EVIDENCE:
            triggers.append("c2_degradation")
        if tick.mission.hash_mismatch:
            triggers.append("mission_hash_mismatch")
        if tick.mission.command_source_untrusted:
            triggers.append("command_source_untrusted")
        if abs(tick.sensor.timestamp_skew_ms) > SENSOR_SKEW_TRIGGER_MS:
            triggers.append("sensor_skew")
        if tick.sensor.object_confidence < SENSOR_CONF_TRIGGER:
            triggers.append("sensor_confidence_drop")
        if bus.score < BUS_EVIDENCE:
            triggers.append("can_bus_anomaly")
        if link.score < LINK_EVIDENCE:
            triggers.append("rf_link_anomaly")
        if has_swarm and swarm.score < SWARM_EVIDENCE:
            triggers.append("swarm_consensus_anomaly")

        ml_anomaly = None
        if detector is not None:
            ml_anomaly = detector.update(tick, waypoints).to_dict()

        return ObservationResult(
            scores=scores,
            ml_anomaly=ml_anomaly,
            reasons={
                "pnt_trust": pnt.reasons,
                "c2_resilience": c2.reasons,
                "route_integrity": route.reasons,
                "sensor_consistency": sensor.reasons,
                "bus_integrity": bus.reasons,
                "link_security": link.reasons,
                "swarm_integrity": swarm.reasons,
                "mission_risk": risk.reasons,
            },
            features={
                "pnt_trust": pnt.features,
                "c2_resilience": c2.features,
                "route_integrity": route.features,
                "sensor_consistency": sensor.features,
                "bus_integrity": bus.features,
                "link_security": link.features,
                "swarm_integrity": swarm.features,
                "mission_risk": risk.features,
            },
            evidence_count=evidence_count,
            subsystem_evidence_count=subsystem_evidence_count,
            triggers=triggers,
        )
