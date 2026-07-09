"""Ticket 4 -- C2 Resilience (0..100). Higher = healthier command-and-control link."""
from __future__ import annotations

from scoring.common import ScoreResult, clamp, penalty
from simulator.models import MissionTick


def compute_c2_resilience(tick: MissionTick) -> ScoreResult:
    c2 = tick.c2
    score = 100.0
    reasons: list[str] = []

    p1 = penalty(c2.latency_ms, warn=120, critical=500, weight=25)
    if p1 > 0:
        reasons.append(f"latency {c2.latency_ms:.0f} ms (-{p1:.1f})")
    p2 = penalty(c2.packet_loss_window, warn=0.05, critical=0.25, weight=25)
    if p2 > 0:
        reasons.append(f"packet loss {c2.packet_loss_window:.2f} (-{p2:.1f})")
    p3 = penalty(c2.heartbeat_gap_s, warn=1.5, critical=5.0, weight=20)
    if p3 > 0:
        reasons.append(f"heartbeat gap {c2.heartbeat_gap_s:.1f} s (-{p3:.1f})")
    p4 = penalty(c2.sequence_gap_count, warn=1, critical=5, weight=15)
    if p4 > 0:
        reasons.append(f"sequence gaps {c2.sequence_gap_count} (-{p4:.1f})")
    p5 = penalty(c2.stale_ratio, warn=0.1, critical=0.4, weight=15)
    if p5 > 0:
        reasons.append(f"stale messages {c2.stale_ratio:.2f} (-{p5:.1f})")

    score = clamp(score - p1 - p2 - p3 - p4 - p5, 0, 100)
    return ScoreResult(
        name="c2_resilience",
        score=score,
        reasons=reasons,
        features={
            "latency_ms": round(c2.latency_ms, 1),
            "packet_loss_window": round(c2.packet_loss_window, 4),
            "heartbeat_gap_s": round(c2.heartbeat_gap_s, 3),
            "sequence_gap_count": c2.sequence_gap_count,
            "stale_ratio": round(c2.stale_ratio, 4),
        },
    )
