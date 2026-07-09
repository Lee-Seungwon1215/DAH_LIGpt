"""Ticket 4 -- Mission Risk (0..100). "Is it safe to move the UGV?" 0=safe, 100=very risky."""
from __future__ import annotations

from scoring.common import ScoreResult, clamp
from simulator.models import UGV_MOVING


def compute_mission_risk(
    pnt_trust: float,
    c2_resilience: float,
    route_integrity: float,
    sensor_consistency: float,
    ugv_state: str,
    bus_integrity: float = 100.0,      # S1 CAN (default healthy -> back-compatible)
    link_security: float = 100.0,      # S2/S3 RF/comms link
    swarm_integrity: float = 100.0,    # S3 swarm
) -> ScoreResult:
    base_risk = max(
        100 - pnt_trust,
        100 - c2_resilience,
        100 - route_integrity,
        100 - sensor_consistency,
        100 - bus_integrity,
        100 - link_security,
        100 - swarm_integrity,
    )

    coupling = 0.0
    reasons: list[str] = []
    if pnt_trust < 75 and c2_resilience < 75:
        coupling += 10
        reasons.append("PNT and C2 both degraded (+10)")
    if pnt_trust < 75 and sensor_consistency < 75:
        coupling += 10
        reasons.append("PNT and sensor both degraded (+10)")
    if route_integrity < 60:
        coupling += 15
        reasons.append("route integrity critical (+15)")
    if bus_integrity < 60:
        coupling += 15
        reasons.append("UGV bus integrity critical (+15)")
    if ugv_state == UGV_MOVING and base_risk > 40:
        coupling += 10
        reasons.append("UGV moving while risk elevated (+10)")

    mission_risk = clamp(base_risk + coupling, 0, 100)
    return ScoreResult(
        name="mission_risk",
        score=mission_risk,
        reasons=reasons,
        features={
            "base_risk": round(base_risk, 3),
            "coupling_penalty": round(coupling, 3),
            "pnt_trust": round(pnt_trust, 3),
            "c2_resilience": round(c2_resilience, 3),
            "route_integrity": round(route_integrity, 3),
            "sensor_consistency": round(sensor_consistency, 3),
            "bus_integrity": round(bus_integrity, 3),
            "link_security": round(link_security, 3),
            "swarm_integrity": round(swarm_integrity, 3),
        },
    )
