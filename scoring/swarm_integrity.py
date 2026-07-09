"""S3 -- swarm consensus integrity (0..100), Byzantine-fault-tolerance view.

Deterministic. Models the fleet-level trust that single-vehicle scores cannot express:
a rogue/forged node poisoning distributed consensus. Uses the classic BFT bound --
consensus is safe only while rogue nodes < 1/3 of the fleet (n >= 3f+1). Detection:
  * consensus_agreement below the BFT-safe fraction  -> consensus under attack
  * rogue_node_count >= ceil(node_count/3)           -> BFT quorum broken
Higher = healthier swarm. (Refs: Lamport BFT; reference scenario 7.)
"""
from __future__ import annotations

import math

from scoring.common import ScoreResult, clamp
from simulator.models import MissionTick

# BFT safety: tolerate up to floor((n-1)/3) rogue nodes; agreement should stay high.
WARN_AGREEMENT = 0.85
CRITICAL_AGREEMENT = 0.66     # at/below 2/3 the fleet can no longer agree safely


def bft_tolerance(node_count: int) -> int:
    """Max rogue nodes BFT can absorb for a fleet of n: floor((n-1)/3)."""
    return max(0, (node_count - 1) // 3)


def compute_swarm_integrity(tick: MissionTick) -> ScoreResult:
    sw = tick.swarm
    if sw is None:
        return ScoreResult(name="swarm_integrity", score=100.0, reasons=[], features={})

    score = 100.0
    reasons: list[str] = []
    tol = bft_tolerance(sw.node_count)

    # 1) rogue nodes beyond BFT tolerance -> quorum broken
    if sw.rogue_node_count > tol:
        over = sw.rogue_node_count - tol
        p = min(60.0, 30.0 + 15.0 * over)
        score -= p
        reasons.append(f"BFT broken: {sw.rogue_node_count} rogue > tolerance {tol} (-{p:.1f})")
    elif sw.rogue_node_count > 0:
        reasons.append(f"{sw.rogue_node_count} rogue node(s) within BFT tolerance {tol}")

    # 2) consensus agreement degraded
    if sw.consensus_agreement < WARN_AGREEMENT:
        span = max(1e-6, WARN_AGREEMENT - CRITICAL_AGREEMENT)
        frac = min(1.0, (WARN_AGREEMENT - sw.consensus_agreement) / span)
        p = 40.0 * frac
        score -= p
        reasons.append(f"consensus agreement {sw.consensus_agreement:.2f} degraded (-{p:.1f})")

    score = clamp(score, 0, 100)
    return ScoreResult(
        name="swarm_integrity", score=score, reasons=reasons,
        features={
            "node_count": sw.node_count,
            "consensus_agreement": round(sw.consensus_agreement, 3),
            "rogue_node_count": sw.rogue_node_count,
            "bft_tolerance": tol,
            "quarantined_node_count": sw.quarantined_node_count,
        },
    )
