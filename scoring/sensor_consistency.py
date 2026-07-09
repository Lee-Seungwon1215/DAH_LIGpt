"""Ticket 4 -- Sensor Consistency (0..100).

Cross-checks the perception sensor against PNT. The sensor independently measures the
world; a large gap between where the sensor places an object and where PNT says the
platform is indicates spoofing/skew. This uses observable fields only (no ground truth).
"""
from __future__ import annotations

from scoring.common import ScoreResult, clamp, distance, penalty
from simulator.models import MissionTick

NOMINAL_SENSOR_RATE_HZ = 10.0


def compute_sensor_consistency(tick: MissionTick) -> ScoreResult:
    s = tick.sensor
    pnt_sensor_distance_m = distance(s.object_pos, tick.uav.gps_pos)
    sensor_rate_drop_ratio = clamp(
        (NOMINAL_SENSOR_RATE_HZ - s.sensor_rate_hz) / NOMINAL_SENSOR_RATE_HZ, 0.0, 1.0
    )

    score = 100.0
    reasons: list[str] = []

    p1 = penalty(abs(s.timestamp_skew_ms), warn=200, critical=1000, weight=35)
    if p1 > 0:
        reasons.append(f"sensor timestamp skew {s.timestamp_skew_ms:.0f} ms (-{p1:.1f})")
    p2 = penalty(1 - s.object_confidence, warn=0.2, critical=0.7, weight=30)
    if p2 > 0:
        reasons.append(f"low object confidence {s.object_confidence:.2f} (-{p2:.1f})")
    p3 = penalty(pnt_sensor_distance_m, warn=10, critical=60, weight=25)
    if p3 > 0:
        reasons.append(f"pnt/sensor object gap {pnt_sensor_distance_m:.1f} m (-{p3:.1f})")
    p4 = penalty(sensor_rate_drop_ratio, warn=0.2, critical=0.7, weight=10)
    if p4 > 0:
        reasons.append(f"sensor rate drop {sensor_rate_drop_ratio:.2f} (-{p4:.1f})")

    score = clamp(score - p1 - p2 - p3 - p4, 0, 100)
    return ScoreResult(
        name="sensor_consistency",
        score=score,
        reasons=reasons,
        features={
            "timestamp_skew_ms": round(s.timestamp_skew_ms, 1),
            "object_confidence": round(s.object_confidence, 3),
            "pnt_sensor_distance_m": round(pnt_sensor_distance_m, 3),
            "sensor_rate_drop_ratio": round(sensor_rate_drop_ratio, 3),
        },
    )
