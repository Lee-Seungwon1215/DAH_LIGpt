"""Ticket 4 -- shared scoring helpers.

All scores are deterministic pure functions -- NEVER computed by an LLM.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from simulator.models import Position, distance

__all__ = ["ScoreResult", "clamp", "penalty", "distance", "distance_point_to_path"]


@dataclass
class ScoreResult:
    name: str
    score: float
    reasons: list[str] = field(default_factory=list)
    features: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "score": round(self.score, 3),
            "reasons": list(self.reasons),
            "features": self.features,
        }


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def penalty(value: float, warn: float, critical: float, weight: float) -> float:
    """Piecewise-linear penalty: 0 at/below warn, full weight at/above critical."""
    if value <= warn:
        return 0.0
    if value >= critical:
        return weight
    ratio = (value - warn) / (critical - warn)
    return ratio * weight


def distance_point_to_segment(p: Position, a: Position, b: Position) -> float:
    """Shortest distance from point p to segment [a, b] (3D)."""
    ax, ay, az = a.x, a.y, a.z
    bx, by, bz = b.x, b.y, b.z
    px, py, pz = p.x, p.y, p.z
    dx, dy, dz = bx - ax, by - ay, bz - az
    seg_len_sq = dx * dx + dy * dy + dz * dz
    if seg_len_sq == 0.0:
        return distance(p, a)
    t = ((px - ax) * dx + (py - ay) * dy + (pz - az) * dz) / seg_len_sq
    t = clamp(t, 0.0, 1.0)
    proj = Position(ax + t * dx, ay + t * dy, az + t * dz)
    return distance(p, proj)


def distance_point_to_path(p: Position, waypoints: list[Position] | None) -> float:
    """Shortest distance from p to the waypoint polyline; 0 if unknown/degenerate."""
    if not waypoints:
        return 0.0
    if len(waypoints) == 1:
        return distance(p, waypoints[0])
    return min(
        distance_point_to_segment(p, a, b)
        for a, b in zip(waypoints, waypoints[1:])
    )
