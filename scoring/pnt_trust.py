"""Ticket 4 -- PNT Trust (0..100). Higher = more trustworthy position/nav/time."""
from __future__ import annotations

from scoring.common import ScoreResult, clamp, distance, distance_point_to_path, penalty
from simulator.models import MissionTick, Position

# Physical envelope for a small recon UAV (used only for anomaly scoring, not control).
MAX_VELOCITY_MPS = 35.0
MAX_ACCEL_MPS2 = 12.0


def _physical_violation_score(velocity_mps: float, accel_mps2: float) -> float:
    v_over = max(0.0, (velocity_mps - MAX_VELOCITY_MPS) / MAX_VELOCITY_MPS)
    a_over = max(0.0, (accel_mps2 - MAX_ACCEL_MPS2) / MAX_ACCEL_MPS2)
    return clamp(max(v_over, a_over), 0.0, 1.0)


def compute_pnt_trust(tick: MissionTick, waypoints: list[Position] | None = None) -> ScoreResult:
    uav = tick.uav
    gps_ins_error_m = distance(uav.gps_pos, uav.ins_pos)
    waypoint_deviation_m = distance_point_to_path(uav.gps_pos, waypoints)
    timestamp_drift_ms = abs(uav.gps_time_offset_ms) + abs(tick.sensor.timestamp_skew_ms) * 0.2
    physical_violation = _physical_violation_score(uav.velocity_mps, uav.accel_mps2)

    score = 100.0
    reasons: list[str] = []

    p1 = penalty(gps_ins_error_m, warn=3, critical=20, weight=35)
    if p1 > 0:
        reasons.append(f"gps/ins mismatch {gps_ins_error_m:.1f} m (-{p1:.1f})")
    p2 = penalty(waypoint_deviation_m, warn=8, critical=50, weight=25)
    if p2 > 0:
        reasons.append(f"gps off planned path {waypoint_deviation_m:.1f} m (-{p2:.1f})")
    p3 = penalty(timestamp_drift_ms, warn=200, critical=1000, weight=20)
    if p3 > 0:
        reasons.append(f"pnt time drift {timestamp_drift_ms:.0f} ms (-{p3:.1f})")
    p4 = penalty(physical_violation, warn=0.2, critical=1.0, weight=20)
    if p4 > 0:
        reasons.append(f"physical envelope violation {physical_violation:.2f} (-{p4:.1f})")

    score = clamp(score - p1 - p2 - p3 - p4, 0, 100)
    return ScoreResult(
        name="pnt_trust",
        score=score,
        reasons=reasons,
        features={
            "gps_ins_error_m": round(gps_ins_error_m, 3),
            "waypoint_deviation_m": round(waypoint_deviation_m, 3),
            "timestamp_drift_ms": round(timestamp_drift_ms, 1),
            "physical_violation_score": round(physical_violation, 3),
        },
    )
