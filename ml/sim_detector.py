"""Unified live neural detector -- ONE real autoencoder over the full observable state.

Replaces the CAN-only live NN so a single learned model covers EVERY attack surface
(PNT, C2, sensor, CAN bus, RF/comms link, mission plan, swarm), not just one channel.

Trained ONCE offline on the sim's normal telemetry and SAVED; the live pipeline only
LOADS the weights and runs inference (no training at demo time). Advisory only:
rule-AND-gated, so an ML false positive / adversarial evasion cannot by itself actuate.
The two public-dataset models (SynCAN, can-train-and-test) validate the *method* on
real data; this model is the same architecture fit to the sim's own feature space.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from scoring.common import distance
from ml.autoencoder import Autoencoder

FEATURE_NAMES = [
    "gps_ins_residual_m", "gps_time_offset_ms",
    "c2_latency_ms", "packet_loss", "heartbeat_gap_s", "stale_ratio", "seq_gap",
    "sensor_skew_ms", "sensor_confidence",
    "can_min_iat_ms", "can_msg_rate_hz", "can_unknown_id", "can_secoc_invalid", "can_replay",
    "link_snr_db", "link_deauth_hz", "link_cell_untrusted", "link_mavlink_invalid", "link_unsigned_ratio",
    "mission_hash_mismatch", "mission_source_untrusted",
    "swarm_agreement", "swarm_rogue_nodes",
]

# which observable channel each feature belongs to -- lets update() attribute an anomaly
# to the channel(s) it actually comes from, instead of a channel-agnostic "something fired".
FEATURE_CHANNEL = {
    "gps_ins_residual_m": "pnt", "gps_time_offset_ms": "pnt",
    "c2_latency_ms": "c2", "packet_loss": "c2", "heartbeat_gap_s": "c2",
    "stale_ratio": "c2", "seq_gap": "c2",
    "sensor_skew_ms": "sensor", "sensor_confidence": "sensor",
    "can_min_iat_ms": "can", "can_msg_rate_hz": "can", "can_unknown_id": "can",
    "can_secoc_invalid": "can", "can_replay": "can",
    "link_snr_db": "link", "link_deauth_hz": "link", "link_cell_untrusted": "link",
    "link_mavlink_invalid": "link", "link_unsigned_ratio": "link",
    "mission_hash_mismatch": "mission", "mission_source_untrusted": "mission",
    "swarm_agreement": "swarm", "swarm_rogue_nodes": "swarm",
}


def features(tick) -> list:
    u, c, s, can, lk = tick.uav, tick.c2, tick.sensor, tick.can, tick.link
    sw, m = tick.swarm, tick.mission
    return [
        distance(u.gps_pos, u.ins_pos), abs(u.gps_time_offset_ms),
        c.latency_ms, c.packet_loss_window, c.heartbeat_gap_s, c.stale_ratio, float(c.sequence_gap_count),
        abs(s.timestamp_skew_ms), s.object_confidence,
        can.min_iat_ms, can.msg_rate_hz, float(can.unknown_id_count),
        0.0 if can.secoc_valid else 1.0, 1.0 if can.replay_suspected else 0.0,
        lk.snr_db, lk.deauth_rate_hz, 0.0 if lk.cell_id_trusted else 1.0,
        0.0 if lk.mavlink_signature_valid else 1.0, lk.unsigned_command_ratio,
        1.0 if m.hash_mismatch else 0.0, 1.0 if m.command_source_untrusted else 0.0,
        (sw.consensus_agreement if sw else 1.0), (float(sw.rogue_node_count) if sw else 0.0),
    ]


@dataclass
class NNAnomaly:
    is_anomaly: bool
    score: float
    threshold: float
    reasons: list = field(default_factory=list)
    channels: list = field(default_factory=list)   # observable channels the anomaly implicates

    def to_dict(self) -> dict:
        return {"is_anomaly": self.is_anomaly, "score": round(self.score, 5),
                "threshold": round(self.threshold, 5), "reasons": list(self.reasons),
                "channels": list(self.channels)}


class SimNeuralDetector:
    def __init__(self, *, seed: int = 4):
        self.ae: Autoencoder | None = None
        self.seed = seed

    def fit(self, normal_ticks: list) -> "SimNeuralDetector":
        import numpy as np
        X = np.array([features(t) for t in normal_ticks], dtype=float)
        d = X.shape[1]
        self.ae = Autoencoder([d, 12, 6, 12, d], seed=self.seed, lr=3e-3)
        self.ae.train(X, epochs=400, batch_size=16)   # percentile threshold ignored; set below
        errs = self.ae.recon_error(X)
        # override with a generous margin above the WORST normal error -> ~0 false positives
        self.ae.threshold = max(float(errs.max()) * 2.0, 1e-4)
        return self

    def update(self, tick) -> NNAnomaly:
        if self.ae is None:
            return NNAnomaly(False, 0.0, 0.0)
        feats = features(tick)
        err, is_anom = self.ae.score(feats)
        reasons, channels = [], []
        if is_anom:
            reasons = [f"NN reconstruction error {err:.2f} > threshold {self.ae.threshold:.2f}"]
            # Attribute by the standardized INPUT deviation |z| per feature, NOT the
            # reconstruction error: the autoencoder entangles features, so recon error of a
            # single-channel attack bleeds across channels, but the raw input deviation
            # cleanly points at the channel whose telemetry actually left its learned normal.
            import numpy as _np
            z = _np.abs(self.ae._standardise(_np.asarray(feats, dtype=float).reshape(1, -1))[0])
            per_ch: dict = {}
            for name, zi in zip(FEATURE_NAMES, z):
                per_ch[FEATURE_CHANNEL[name]] = per_ch.get(FEATURE_CHANNEL[name], 0.0) + float(zi)
            total = sum(per_ch.values()) or 1.0
            channels = [c for c, v in sorted(per_ch.items(), key=lambda kv: -kv[1]) if v / total >= 0.20]
            if not channels:
                channels = [max(per_ch, key=per_ch.get)]
        return NNAnomaly(is_anom, err, self.ae.threshold or 0.0, reasons, channels)

    # -- persistence: train once, save, then load for inference-only demos --
    def save(self, path) -> None:
        if self.ae:
            self.ae.save(path)

    @classmethod
    def load(cls, path) -> "SimNeuralDetector":
        det = cls()
        det.ae = Autoencoder.load(path)
        return det

    def model_card(self) -> dict:
        if not self.ae:
            return {"fitted": False}
        c = self.ae.summary()
        c["fitted"] = True
        c["features"] = FEATURE_NAMES
        c["n_features"] = len(FEATURE_NAMES)
        return c
