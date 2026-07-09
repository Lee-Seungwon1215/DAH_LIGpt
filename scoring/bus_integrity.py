"""S1 -- CAN bus integrity (0..100) for the UGV internal bus.

Deterministic, rule-based (NOT ML). The reference materials deliberately keep the
UGV internal-bus IDS rule-based for interpretability + certification (SecOC gateway,
CAN timing IDS). Detects replay/DoS injection via message-timing anomalies:
  * min inter-arrival time (IAT) below the physical floor  -> flood / high-rate injection
  * message rate spike                                     -> DoS
  * unknown (non-allowlisted) CAN IDs                      -> injected frames
  * SecOC MAC invalid / replay suspected                   -> forged/replayed frames
Higher score = healthier bus. (Refs: Miller & Valasek 2015; CANShield; SecOC.)
"""
from __future__ import annotations

from scoring.common import ScoreResult, clamp
from simulator.models import MissionTick

# Physical CAN timing envelope for the modelled control traffic.
NOMINAL_IAT_MS = 10.0        # a control ID is expected ~every 10 ms
CRITICAL_IAT_MS = 5.0        # <= 5 ms sustained duplicate == flood/replay (ref: 5 ms marker)
NOMINAL_RATE_HZ = 100.0
CRITICAL_RATE_HZ = 180.0


def compute_bus_integrity(tick: MissionTick) -> ScoreResult:
    can = tick.can
    score = 100.0
    reasons: list[str] = []

    # 1) inter-arrival time too short -> high-frequency injection / replay flood
    if can.min_iat_ms < NOMINAL_IAT_MS:
        # map [NOMINAL..CRITICAL] ms onto [0..45] penalty (fully penalised at/below CRITICAL)
        span = max(1e-6, NOMINAL_IAT_MS - CRITICAL_IAT_MS)
        frac = min(1.0, (NOMINAL_IAT_MS - can.min_iat_ms) / span)
        p = 45.0 * frac
        score -= p
        reasons.append(f"CAN IAT {can.min_iat_ms:.1f}ms < {NOMINAL_IAT_MS}ms (-{p:.1f})")

    # 2) message-rate spike -> DoS
    if can.msg_rate_hz > NOMINAL_RATE_HZ:
        span = max(1e-6, CRITICAL_RATE_HZ - NOMINAL_RATE_HZ)
        frac = min(1.0, (can.msg_rate_hz - NOMINAL_RATE_HZ) / span)
        p = 20.0 * frac
        score -= p
        reasons.append(f"CAN rate {can.msg_rate_hz:.0f}Hz elevated (-{p:.1f})")

    # 3) unknown / non-allowlisted IDs -> injected frames (whitelist IDS)
    if can.unknown_id_count > 0:
        p = min(25.0, 8.0 * can.unknown_id_count)
        score -= p
        reasons.append(f"{can.unknown_id_count} unknown CAN ID(s) (-{p:.1f})")

    # 4) SecOC authentication failure / replay -> forged frames
    if not can.secoc_valid:
        score -= 30.0
        reasons.append("SecOC MAC invalid (-30)")
    if can.replay_suspected:
        score -= 20.0
        reasons.append("CAN replay suspected (-20)")

    score = clamp(score, 0, 100)
    return ScoreResult(
        name="bus_integrity", score=score, reasons=reasons,
        features={
            "min_iat_ms": round(can.min_iat_ms, 3),
            "msg_rate_hz": round(can.msg_rate_hz, 3),
            "unknown_id_count": can.unknown_id_count,
            "secoc_valid": can.secoc_valid,
            "replay_suspected": can.replay_suspected,
        },
    )
