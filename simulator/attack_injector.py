"""Ticket 3 -- AttackInjector.

SAFETY: every function here mutates ONLY internal MissionTick dataclass fields.
There is no RF, no GNSS transmission, no network packet manipulation, no real
MAVLink injection, no vehicle control. Attacks are pure in-memory state edits.

An attack is modelled as an ``AttackEffect`` with a time profile (ramp -> hold ->
decay). The RedAgent (agents/red_agent.py) schedules effects from the scenario
timeline and, each tick, asks the injector to stamp the *current* intensity onto a
freshly-generated baseline tick. Because the baseline is regenerated every tick,
Blue mitigations that clear/damp an effect take hold on the following ticks --
this is what lets the system recover.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from simulator.models import MissionTick, Position

MOCK_NOTE = "mock: internal MissionTick state-field mutation only (no real RF/GPS/network)"

# Fixed lateral unit direction for injected PNT drift (deterministic).
_DRIFT_DIR = (0.8, 0.6, 0.0)
# Nominal baselines the effects perturb *away from*.
_NOMINAL_LATENCY = 55.0
_NOMINAL_HEARTBEAT = 0.5


@dataclass
class AttackEventResult:
    """Evidence-friendly record of an attack event activation."""
    t: float
    event: str
    kind: str
    params: dict
    label: str
    note: str = MOCK_NOTE

    def to_dict(self) -> dict:
        return {
            "t": self.t,
            "event": self.event,
            "kind": self.kind,
            "params": self.params,
            "label": self.label,
            "note": self.note,
        }


@dataclass
class AttackEffect:
    """A scheduled attack with a ramp/hold/decay intensity profile."""
    kind: str
    start: float
    params: dict
    ramp_s: float = 6.0
    hold_s: float = 20.0
    decay_s: float = 10.0
    persistent: bool = False   # stays at full intensity until Blue clears it
    cleared: bool = False      # set True by a Blue mitigation
    damp: float = 1.0          # reduced by Blue mitigations to speed recovery
    label: str = ""

    def intensity(self, t: float) -> float:
        if self.cleared or t < self.start:
            return 0.0
        if self.persistent:
            return self.damp
        elapsed = t - self.start
        if elapsed < self.ramp_s:
            base = elapsed / self.ramp_s if self.ramp_s > 0 else 1.0
        elif elapsed < self.ramp_s + self.hold_s:
            base = 1.0
        elif elapsed < self.ramp_s + self.hold_s + self.decay_s:
            base = 1.0 - (elapsed - self.ramp_s - self.hold_s) / self.decay_s
        else:
            base = 0.0
        return max(0.0, base) * self.damp

    def is_expired(self, t: float) -> bool:
        if self.cleared:
            return True
        if self.persistent:
            return False
        return (t - self.start) >= (self.ramp_s + self.hold_s + self.decay_s)


class AttackInjector:
    """Stateless application of attack effects onto a MissionTick (mock only)."""

    # -- individual, directly-testable mutations -----------------------------
    @staticmethod
    def apply_pnt_drift(tick: MissionTick, drift_m: float) -> None:
        """Shift gps_pos + gps time offset. true_pos and ins_pos are NOT touched."""
        tick.uav.gps_pos = Position(
            tick.uav.gps_pos.x + _DRIFT_DIR[0] * drift_m,
            tick.uav.gps_pos.y + _DRIFT_DIR[1] * drift_m,
            tick.uav.gps_pos.z + _DRIFT_DIR[2] * drift_m,
        )
        tick.uav.gps_time_offset_ms += 25.0 * drift_m

    @staticmethod
    def apply_pnt_bias(tick: MissionTick, bias_m: float, intensity: float) -> None:
        """Stealth (sub-threshold) lateral GPS bias -- NO time-offset accumulation.

        Models an adaptive spoofer that holds the GPS/INS position error *below*
        the instantaneous alarm level so every fixed-threshold rule stays silent
        (cf. adaptive EKF-evasion, Jung et al. arXiv:2506.08445, 2025). Unlike
        ``apply_pnt_drift`` this touches ONLY gps_pos -- not gps_time_offset_ms --
        so no timestamp penalty ever fires. Detecting this is the whole reason
        the learned CUSUM residual detector (scoring/anomaly_detector.py) exists.
        """
        b = bias_m * intensity
        tick.uav.gps_pos = Position(
            tick.uav.gps_pos.x + _DRIFT_DIR[0] * b,
            tick.uav.gps_pos.y + _DRIFT_DIR[1] * b,
            tick.uav.gps_pos.z + _DRIFT_DIR[2] * b,
        )

    @staticmethod
    def apply_c2_latency(tick: MissionTick, target_latency_ms: float, intensity: float) -> None:
        extra = (target_latency_ms - _NOMINAL_LATENCY) * intensity
        tick.c2.latency_ms += max(0.0, extra)

    @staticmethod
    def apply_packet_loss(tick: MissionTick, loss_rate: float, heartbeat_gap_s: float,
                          intensity: float) -> None:
        tick.c2.packet_loss_window += loss_rate * intensity
        tick.c2.heartbeat_gap_s += max(0.0, (heartbeat_gap_s - _NOMINAL_HEARTBEAT)) * intensity
        tick.c2.stale_ratio += 0.18 * intensity
        tick.c2.sequence_gap_count += int(round(4 * intensity))

    @staticmethod
    def apply_mission_mismatch(tick: MissionTick, new_hash: str, command_source: str) -> None:
        tick.mission.current_hash = new_hash
        tick.mission.command_source = command_source

    @staticmethod
    def apply_backup_wipe(tick: MissionTick) -> None:
        """Destroy the last-verified-plan backup so a tampered plan CANNOT be restored.

        Models an attacker that corrupts/wipes the on-board verified-plan store. With
        no restorable backup, 'reject+restore' can no longer recover the mission, so the
        policy must escalate to a governed mission_abort (held for operator approval).
        """
        tick.mission.last_verified_plan_available = False

    # -- S1 UGV CAN bus --------------------------------------------------------
    @staticmethod
    def apply_can_flood(tick: MissionTick, target_iat_ms: float, intensity: float) -> None:
        """High-frequency CAN injection / DoS: drives inter-arrival time down + rate up."""
        tick.can.min_iat_ms = 10.0 - (10.0 - target_iat_ms) * intensity
        tick.can.msg_rate_hz = 100.0 + 120.0 * intensity
        tick.can.unknown_id_count += int(round(3 * intensity))

    @staticmethod
    def apply_can_stealth(tick: MissionTick, target_rate: float, intensity: float) -> None:
        """Sub-threshold CAN manipulation: ONLY a mild message-rate rise.

        Kept below the rule's rate/IAT alarms (bus_integrity stays > 80), so the
        rule IDS is silent -- but it shifts the joint distribution the learned NN
        modelled, so the CAN autoencoder still flags it. Demonstrates the NN catching
        what fixed thresholds miss (the CAN analogue of stealth PNT drift)."""
        tick.can.msg_rate_hz = 95.0 + (target_rate - 95.0) * intensity

    @staticmethod
    def apply_can_replay(tick: MissionTick, intensity: float) -> None:
        """CAN replay of recorded control frames -> SecOC MAC fails, replay flagged."""
        if intensity <= 0.0:
            return
        tick.can.replay_suspected = True
        tick.can.secoc_valid = False
        tick.can.unknown_id_count += int(round(2 * intensity))

    # -- S3 RF jamming / S3 WiFi-BT / S3 LTE / S2 MAVLink ----------------------
    @staticmethod
    def apply_rf_jamming(tick: MissionTick, target_rssi_dbm: float, noise_rise_db: float,
                         intensity: float) -> None:
        """Broadband jamming: RSSI collapses, noise floor rises -> SNR drops."""
        tick.link.rssi_dbm = -60.0 + (target_rssi_dbm - (-60.0)) * intensity
        tick.link.noise_floor_dbm = -95.0 + noise_rise_db * intensity

    @staticmethod
    def apply_wifi_deauth(tick: MissionTick, deauth_rate_hz: float, intensity: float) -> None:
        """WiFi/BT deauth flood + rogue AP (SkyJack/Parrot-style takeover)."""
        tick.link.deauth_rate_hz += deauth_rate_hz * intensity
        if intensity > 0.5:
            tick.link.rogue_ap_suspected = True

    @staticmethod
    def apply_lte_spoof(tick: MissionTick, intensity: float) -> None:
        """LTE/5G false base station (IMSI-catcher) -> cell id no longer trusted."""
        if intensity > 0.0:
            tick.link.cell_id_trusted = False

    @staticmethod
    def apply_mavlink_injection(tick: MissionTick, unsigned_ratio: float, intensity: float) -> None:
        """Unsigned MAVLink command injection (+ fake heartbeat masking)."""
        if intensity > 0.0:
            tick.link.mavlink_signature_valid = False
        tick.link.unsigned_command_ratio = max(
            tick.link.unsigned_command_ratio, unsigned_ratio * intensity)

    # -- S3 swarm consensus ----------------------------------------------------
    @staticmethod
    def apply_swarm_consensus_attack(tick: MissionTick, rogue_nodes: float, intensity: float) -> None:
        """Rogue/forged nodes poison distributed consensus (agreement collapses)."""
        if tick.swarm is None:
            return
        tick.swarm.rogue_node_count = int(round(rogue_nodes * intensity))
        tick.swarm.consensus_agreement = max(0.0, 1.0 - 0.5 * intensity)

    @staticmethod
    def apply_sensor_timestamp_skew(tick: MissionTick, skew_ms: float, intensity: float) -> None:
        tick.sensor.timestamp_skew_ms += skew_ms * intensity

    @staticmethod
    def apply_sensor_confidence_drop(tick: MissionTick, target_confidence: float,
                                     intensity: float) -> None:
        drop = (tick.sensor.object_confidence - target_confidence) * intensity
        if drop > 0:
            tick.sensor.object_confidence = max(target_confidence,
                                                tick.sensor.object_confidence - drop)

    # -- effect dispatcher ---------------------------------------------------
    def apply_effect(self, tick: MissionTick, effect: AttackEffect, t: float) -> str | None:
        """Apply one active effect at intensity(t). Returns a label if it acted."""
        intensity = effect.intensity(t)
        if intensity <= 0.0 and effect.kind != "mission_tamper":
            return None
        p = effect.params
        if effect.kind == "pnt_drift":
            self.apply_pnt_drift(tick, p["drift_m"] * intensity)
            return "pnt_drift"
        if effect.kind == "pnt_bias":
            self.apply_pnt_bias(tick, p["bias_m"], intensity)
            return "pnt_bias"
        if effect.kind == "c2_latency":
            self.apply_c2_latency(tick, p["latency_ms"], intensity)
            return "c2_latency"
        if effect.kind == "packet_loss":
            self.apply_packet_loss(tick, p["loss_rate"], p.get("heartbeat_gap_s", 2.0), intensity)
            return "packet_loss"
        if effect.kind == "mission_tamper":
            if effect.cleared or intensity <= 0.0:
                return None
            self.apply_mission_mismatch(tick, p["new_hash"], p.get("command_source", "GCS_UNAUTH"))
            return "mission_tamper"
        if effect.kind == "backup_wipe":
            if effect.cleared:
                return None
            self.apply_backup_wipe(tick)
            return "backup_wipe"
        if effect.kind == "can_flood":
            self.apply_can_flood(tick, p.get("target_iat_ms", 5.0), intensity)
            return "can_flood"
        if effect.kind == "can_replay":
            self.apply_can_replay(tick, intensity)
            return "can_replay"
        if effect.kind == "can_stealth":
            self.apply_can_stealth(tick, p.get("target_rate", 150.0), intensity)
            return "can_stealth"
        if effect.kind == "rf_jamming":
            self.apply_rf_jamming(tick, p.get("target_rssi_dbm", -95.0),
                                  p.get("noise_rise_db", 30.0), intensity)
            return "rf_jamming"
        if effect.kind == "wifi_deauth":
            self.apply_wifi_deauth(tick, p.get("deauth_rate_hz", 8.0), intensity)
            return "wifi_deauth"
        if effect.kind == "lte_spoof":
            self.apply_lte_spoof(tick, intensity)
            return "lte_spoof"
        if effect.kind == "mavlink_injection":
            self.apply_mavlink_injection(tick, p.get("unsigned_ratio", 0.5), intensity)
            return "mavlink_injection"
        if effect.kind == "swarm_consensus":
            if tick.swarm is None:
                return None      # single-vehicle tick: nothing to attack -> no phantom label
            self.apply_swarm_consensus_attack(tick, p.get("rogue_nodes", 2), intensity)
            return "swarm_consensus"
        if effect.kind == "sensor_skew":
            self.apply_sensor_timestamp_skew(tick, p["skew_ms"], intensity)
            return "sensor_skew"
        if effect.kind == "sensor_conf":
            self.apply_sensor_confidence_drop(tick, p["confidence"], intensity)
            return "sensor_conf"
        return None
