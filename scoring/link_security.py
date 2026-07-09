"""S2/S3 -- RF + comms-link security (0..100).

Deterministic, rule-based. Covers the physical + message layers of the wireless link,
which are distinct from C2 *quality* (latency/loss, scored separately):
  * S3 RF jamming     -> RSSI drop + noise-floor rise => low SNR (distinct from packet loss)
  * S3 WiFi/BT takeover -> deauth-frame flood, rogue AP (SkyJack/Parrot)
  * S3 LTE/5G spoof   -> untrusted cell id (IMSI-catcher)
  * S2 MAVLink inject -> invalid v2 signature / high unsigned-command ratio
Higher = healthier link. (Refs: Plötz 2021; DJI DroneID NDSS 2023; MAVSec.)
"""
from __future__ import annotations

from scoring.common import ScoreResult, clamp, penalty
from simulator.models import MissionTick

# RF envelope (dB). Nominal SNR ~35 dB; jamming collapses it.
NOMINAL_SNR_DB = 35.0
WARN_SNR_DB = 20.0
CRITICAL_SNR_DB = 6.0


def compute_link_security(tick: MissionTick) -> ScoreResult:
    link = tick.link
    score = 100.0
    reasons: list[str] = []

    # 1) RF jamming -> low SNR (penalise as SNR falls from WARN to CRITICAL)
    snr = link.snr_db
    if snr < WARN_SNR_DB:
        # penalty rises as SNR drops (invert: use (WARN - snr))
        p = penalty(WARN_SNR_DB - snr, warn=0.0, critical=WARN_SNR_DB - CRITICAL_SNR_DB, weight=40)
        score -= p
        reasons.append(f"RF jamming: SNR {snr:.0f}dB (rssi={link.rssi_dbm:.0f}, noise={link.noise_floor_dbm:.0f}) (-{p:.1f})")

    # 2) WiFi/BT deauth flood
    if link.deauth_rate_hz > 0:
        p = min(25.0, 5.0 * link.deauth_rate_hz)
        score -= p
        reasons.append(f"deauth flood {link.deauth_rate_hz:.0f}/s (-{p:.1f})")
    if link.rogue_ap_suspected:
        score -= 20.0
        reasons.append("rogue AP / evil-twin suspected (-20)")

    # 3) LTE/5G cell spoof (IMSI-catcher)
    if not link.cell_id_trusted:
        score -= 25.0
        reasons.append("untrusted cell id (IMSI-catcher) (-25)")

    # 4) MAVLink message injection (unsigned / bad signature)
    if not link.mavlink_signature_valid:
        score -= 25.0
        reasons.append("MAVLink signature invalid (-25)")
    if link.unsigned_command_ratio > 0.0:
        p = min(25.0, 50.0 * link.unsigned_command_ratio)
        score -= p
        reasons.append(f"unsigned command ratio {link.unsigned_command_ratio:.2f} (-{p:.1f})")

    score = clamp(score, 0, 100)
    return ScoreResult(
        name="link_security", score=score, reasons=reasons,
        features={
            "snr_db": round(snr, 3),
            "rssi_dbm": round(link.rssi_dbm, 3),
            "noise_floor_dbm": round(link.noise_floor_dbm, 3),
            "deauth_rate_hz": round(link.deauth_rate_hz, 3),
            "rogue_ap_suspected": link.rogue_ap_suspected,
            "cell_id_trusted": link.cell_id_trusted,
            "mavlink_signature_valid": link.mavlink_signature_valid,
            "unsigned_command_ratio": round(link.unsigned_command_ratio, 3),
        },
    )
