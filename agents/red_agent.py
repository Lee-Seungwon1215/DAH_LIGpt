"""Ticket 3 -- RedAgent.

Reads a scenario timeline and, each tick, injects the scheduled *synthetic* attacks
into the MissionTick via the AttackInjector. Deterministic: the same (scenario, t)
always yields the same perturbation.

SAFETY: the RedAgent performs no real attack. It only schedules AttackEffects whose
application is pure MissionTick field mutation. Blue mitigations feed back through
``clear_mission_tamper()`` / ``accelerate_c2_recovery()`` so recovery is possible.
"""
from __future__ import annotations

from simulator.attack_injector import AttackEffect, AttackEventResult, AttackInjector
from simulator.models import MissionTick

# event name -> (effect kind, default profile kwargs, param extractor)
_MITIGATABLE_C2 = {"c2_latency", "packet_loss"}


class RedAgent:
    def __init__(self, timeline: list[dict] | None = None, *, injector: AttackInjector | None = None,
                 tick_s: float = 1.0):
        self.timeline = list(timeline or [])
        self.injector = injector or AttackInjector()
        self.tick_s = tick_s
        self.effects: list[AttackEffect] = []
        self._activated: set[int] = set()
        self.attack_events: list[AttackEventResult] = []

    @classmethod
    def from_scenario(cls, scenario: dict, **kwargs) -> "RedAgent":
        return cls(scenario.get("timeline", []), tick_s=float(scenario.get("tick_s", 1.0)), **kwargs)

    # ------------------------------------------------------------- scheduling
    def _build_effect(self, ev: dict) -> tuple[AttackEffect, AttackEventResult] | None:
        name = ev.get("event")
        t = float(ev.get("t", 0.0))
        if name == "inject_pnt_drift":
            eff = AttackEffect(
                kind="pnt_drift", start=t, params={"drift_m": float(ev["drift_m"])},
                ramp_s=8.0, hold_s=float(ev.get("duration_s", 20.0)), decay_s=10.0,
                label="pnt_drift",
            )
        elif name == "increase_c2_latency":
            eff = AttackEffect(
                kind="c2_latency", start=t, params={"latency_ms": float(ev["latency_ms"])},
                ramp_s=3.0, hold_s=float(ev.get("duration_s", 25.0)), decay_s=15.0,
                label="c2_latency",
            )
        elif name == "drop_packets":
            eff = AttackEffect(
                kind="packet_loss", start=t,
                params={"loss_rate": float(ev["loss_rate"]),
                        "heartbeat_gap_s": float(ev.get("heartbeat_gap_s", 2.0))},
                ramp_s=3.0, hold_s=float(ev.get("duration_s", 18.0)), decay_s=12.0,
                label="packet_loss",
            )
        elif name == "mission_plan_mismatch":
            eff = AttackEffect(
                kind="mission_tamper", start=t,
                params={"new_hash": str(ev["new_hash"]),
                        "command_source": str(ev.get("command_source", "GCS_UNAUTH"))},
                persistent=True, label="mission_tamper",
            )
        elif name == "wipe_verified_backup":
            eff = AttackEffect(
                kind="backup_wipe", start=t, params={},
                persistent=True, label="backup_wipe",
            )
        elif name == "inject_can_flood":
            eff = AttackEffect(
                kind="can_flood", start=t,
                params={"target_iat_ms": float(ev.get("target_iat_ms", 5.0))},
                ramp_s=3.0, hold_s=float(ev.get("duration_s", 20.0)), decay_s=8.0,
                label="can_flood",
            )
        elif name == "inject_stealth_can":
            eff = AttackEffect(
                kind="can_stealth", start=t,
                params={"target_rate": float(ev.get("target_rate", 150.0))},
                ramp_s=6.0, hold_s=float(ev.get("duration_s", 25.0)), decay_s=8.0,
                label="can_stealth",
            )
        elif name == "inject_can_replay":
            eff = AttackEffect(
                kind="can_replay", start=t, params={},
                ramp_s=2.0, hold_s=float(ev.get("duration_s", 18.0)), decay_s=6.0,
                label="can_replay",
            )
        elif name == "inject_rf_jamming":
            eff = AttackEffect(
                kind="rf_jamming", start=t,
                params={"target_rssi_dbm": float(ev.get("target_rssi_dbm", -95.0)),
                        "noise_rise_db": float(ev.get("noise_rise_db", 30.0))},
                ramp_s=3.0, hold_s=float(ev.get("duration_s", 22.0)), decay_s=12.0,
                label="rf_jamming",
            )
        elif name == "inject_wifi_deauth":
            eff = AttackEffect(
                kind="wifi_deauth", start=t,
                params={"deauth_rate_hz": float(ev.get("deauth_rate_hz", 8.0))},
                ramp_s=2.0, hold_s=float(ev.get("duration_s", 18.0)), decay_s=6.0,
                label="wifi_deauth",
            )
        elif name == "inject_lte_spoof":
            eff = AttackEffect(
                kind="lte_spoof", start=t, params={},
                ramp_s=2.0, hold_s=float(ev.get("duration_s", 18.0)), decay_s=6.0,
                label="lte_spoof",
            )
        elif name == "inject_mavlink_injection":
            eff = AttackEffect(
                kind="mavlink_injection", start=t,
                params={"unsigned_ratio": float(ev.get("unsigned_ratio", 0.5))},
                ramp_s=2.0, hold_s=float(ev.get("duration_s", 18.0)), decay_s=6.0,
                label="mavlink_injection",
            )
        elif name == "inject_swarm_consensus_attack":
            eff = AttackEffect(
                kind="swarm_consensus", start=t,
                params={"rogue_nodes": float(ev.get("rogue_nodes", 2))},
                ramp_s=3.0, hold_s=float(ev.get("duration_s", 22.0)), decay_s=8.0,
                label="swarm_consensus",
            )
        elif name == "inject_stealth_pnt_bias":
            eff = AttackEffect(
                kind="pnt_bias", start=t, params={"bias_m": float(ev["bias_m"])},
                ramp_s=float(ev.get("ramp_s", 10.0)),
                hold_s=float(ev.get("duration_s", 40.0)), decay_s=8.0,
                label="pnt_bias",
            )
        elif name == "sensor_timestamp_skew":
            eff = AttackEffect(
                kind="sensor_skew", start=t, params={"skew_ms": float(ev["skew_ms"])},
                ramp_s=3.0, hold_s=float(ev.get("duration_s", 18.0)), decay_s=10.0,
                label="sensor_skew",
            )
        elif name == "sensor_confidence_drop":
            eff = AttackEffect(
                kind="sensor_conf", start=t, params={"confidence": float(ev["confidence"])},
                ramp_s=3.0, hold_s=float(ev.get("duration_s", 18.0)), decay_s=10.0,
                label="sensor_conf",
            )
        else:
            return None  # mission_start or unknown -> no effect
        result = AttackEventResult(t=t, event=name, kind=eff.kind, params=dict(eff.params),
                                   label=eff.label)
        return eff, result

    # ---------------------------------------------------------------- driving
    def apply(self, tick: MissionTick, t: float) -> list[AttackEventResult]:
        """Activate any events scheduled at ``t`` and stamp all active effects onto tick."""
        newly: list[AttackEventResult] = []
        tol = self.tick_s / 2.0
        for idx, ev in enumerate(self.timeline):
            if idx in self._activated:
                continue
            if abs(float(ev.get("t", -1)) - t) <= tol:
                built = self._build_effect(ev)
                self._activated.add(idx)
                if built is not None:
                    eff, result = built
                    self.effects.append(eff)
                    self.attack_events.append(result)
                    newly.append(result)

        applied_labels: list[str] = []
        for eff in self.effects:
            label = self.injector.apply_effect(tick, eff, t)
            if label and label not in applied_labels:
                applied_labels.append(label)
        for label in applied_labels:
            if label not in tick.labels:
                tick.labels.append(label)
        return newly

    # ----------------------------------------------------- Blue mitigations
    def clear_mission_tamper(self) -> None:
        """Called after Blue rejects/restores a tampered plan."""
        for eff in self.effects:
            if eff.kind == "mission_tamper":
                eff.cleared = True

    def accelerate_c2_recovery(self, factor: float = 0.35) -> None:
        """Called after state_resync / discard_stale_messages: speed C2 recovery."""
        for eff in self.effects:
            if eff.kind in _MITIGATABLE_C2:
                eff.damp *= factor

    def clear_effects_by_kind(self, kinds: set[str]) -> None:
        """Mark matching active effects cleared (a Blue mitigation stopped the attack)."""
        for eff in self.effects:
            if eff.kind in kinds:
                eff.cleared = True

    def notify_defense_action(self, action: str) -> None:
        """Map an executed Blue action to the matching effect mitigation."""
        if action in ("reject_mission_update", "restore_verified_plan"):
            self.clear_mission_tamper()
        elif action in ("state_resync", "discard_stale_messages"):
            self.accelerate_c2_recovery()
        elif action == "isolate_can_segment":
            self.clear_effects_by_kind({"can_flood", "can_replay"})
        elif action == "switch_frequency":
            self.clear_effects_by_kind({"rf_jamming", "wifi_deauth", "lte_spoof", "mavlink_injection"})
        elif action == "isolate_swarm_node":
            self.clear_effects_by_kind({"swarm_consensus"})
