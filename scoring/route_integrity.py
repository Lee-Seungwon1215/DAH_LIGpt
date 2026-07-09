"""Ticket 4 -- Route Integrity (0..100). Higher = mission plan is authentic/verified."""
from __future__ import annotations

from scoring.common import ScoreResult, clamp
from simulator.models import MissionTick


def compute_route_integrity(tick: MissionTick) -> ScoreResult:
    m = tick.mission
    score = 100.0
    reasons: list[str] = []

    if m.hash_mismatch:
        score -= 50
        reasons.append(f"plan hash mismatch (current={m.current_hash} != approved={m.approved_hash}) (-50)")
    if m.command_source_untrusted:
        score -= 25
        reasons.append(f"untrusted command_source={m.command_source} (-25)")
    if m.geofence_violation_predicted:
        score -= 20
        reasons.append("predicted geofence violation (-20)")
    if not m.waypoint_sequence_valid:
        score -= 20
        reasons.append("invalid waypoint sequence (-20)")

    score = clamp(score, 0, 100)
    return ScoreResult(
        name="route_integrity",
        score=score,
        reasons=reasons,
        features={
            "hash_mismatch": m.hash_mismatch,
            "command_source": m.command_source,
            "command_source_untrusted": m.command_source_untrusted,
            "geofence_violation_predicted": m.geofence_violation_predicted,
            "waypoint_sequence_valid": m.waypoint_sequence_valid,
            "last_verified_plan_available": m.last_verified_plan_available,
        },
    )
