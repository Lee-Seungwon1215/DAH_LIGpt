"""Hybrid detection (F1) -- physics-guided residual anomaly detector.

WHY THIS EXISTS
---------------
The rule/threshold detectors in ``scoring/`` fire only when an *instantaneous*
observable crosses a fixed bound (e.g. PNT Trust < 80). That is correct and
fast for overt attacks, but it is structurally blind to a **gradual, sub-threshold
bias**: a slow GPS/INS divergence held just under the alarm level -- the classic
stealth-spoofing profile (Humphreys et al., ION GNSS 2008; C4ADS 2019).
An adaptive attacker can even keep an EKF innovation ratio < 1.0 by injecting
~0.1 m every 0.1 s and drive an autopilot off course while every fixed alarm
stays silent (Jung, Hong & Yoon, arXiv:2506.08445, 2025).

WHAT IT IS (and is NOT)
-----------------------
This is a *learned* unsupervised change-detector, not another hand-tuned rule:
``fit()`` estimates a baseline mean/std of the GPS-INS residual FROM DATA, and
``update()`` runs a one-sided CUSUM (Page, 1954) on the standardised residual.
That is exactly the **physics-based innovation-monitoring** approach that the
navigation-security literature calls the operational state of the art for spoof
detection (GPS-INS tight-coupling + KF residual; MDPI Sensors 24(4):1116, 2024;
Springer Satellite Navigation 2026) -- NOT a deep net. A deep LSTM/CNN was
*deliberately rejected* here: (a) it is non-deterministic and uncertifiable in a
control context (DO-178C determinism; EASA AI Concept Paper Issue 2), and (b) it
generalises poorly out-of-distribution (TEXBAT >99% -> ~44% on DS7; Satellite
Navigation 2026) while adding an evasion/poisoning attack surface (NIST AI
100-2e2025; MITRE ATLAS). A lightweight, deterministic, fully-inspectable CUSUM
gives the same gradual-drift sensitivity with none of those liabilities.

SAFETY / ADVERSARIAL-ML POSTURE
-------------------------------
The detector is **advisory only**. It raises an anomaly flag and adds evidence;
it NEVER authorises an action by itself. Safety-critical actuation stays with the
deterministic PolicyEngine, and this detector's flag is combined with the rule
signal by an AND-gate for any escalation (see ObserverAgent / SPEC). Therefore a
false positive, concept drift, or an adversarial evasion of THIS detector cannot
by itself move the vehicle -- it can only ask the deterministic policy to look
harder. The fit sample size, baseline, and a model hash are emitted so every
decision remains reproducible and auditable (NIST AI RMF: Measurable/Governable).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

from scoring.common import distance, distance_point_to_path
from simulator.models import MissionTick, Position

# One-sided CUSUM parameters. k = slack in std units (ignore drift below k*sigma);
# h = decision threshold in cumulative std units. Chosen for a ~3-tick detection
# delay on a ~2.5 sigma sustained bias, with zero alarms on nominal flight.
DEFAULT_SLACK_K = 0.5
DEFAULT_THRESHOLD_H = 4.0

# Physical noise floor for the GPS-INS residual (metres). Nominal GPS/INS
# disagreement is never exactly zero on real hardware; flooring sigma here keeps
# the detector from over-reacting to negligible values and encodes a physical
# prior rather than a data artefact of the zero-noise mock.
RESIDUAL_SIGMA_FLOOR_M = 1.0
WAYPOINT_SIGMA_FLOOR_M = 2.0
# G3: broaden ML coverage beyond PNT -> also monitor C2 + sensor sub-threshold drift.
NOMINAL_C2_LATENCY_MS = 55.0
NOMINAL_SENSOR_SKEW_MS = 20.0
C2_RESIDUAL_SIGMA_FLOOR_MS = 8.0
SENSOR_RESIDUAL_SIGMA_FLOOR_MS = 8.0

# Fit-window integrity (anti data-poisoning). Physics bounds what a *nominal* mean
# can be: a genuinely attack-free window cannot sustain a large residual. If the
# learned baseline mean exceeds these bounds, the fit window was almost certainly
# poisoned (an attack was present during 'learn-normal'); we REJECT the learned mean
# and fall back to the physics prior so the detector is not blinded into treating the
# attack as normal. (NIST AI 100-2e2025 poisoning defense.)
MAX_NOMINAL_MEAN = {
    "gps_ins_residual_m": 1.5, "waypoint_deviation_m": 4.0,
    "c2_latency_residual_ms": 15.0, "sensor_skew_residual_ms": 15.0,
}
PHYSICS_PRIOR_MEAN = {
    "gps_ins_residual_m": 0.0, "waypoint_deviation_m": 0.0,
    "c2_latency_residual_ms": 0.0, "sensor_skew_residual_ms": 0.0,
}


def _gps_ins_residual_m(tick: MissionTick) -> float:
    """Primary physics-consistency feature: GPS vs INS position disagreement."""
    return distance(tick.uav.gps_pos, tick.uav.ins_pos)


def _waypoint_deviation_m(tick: MissionTick, waypoints: list[Position] | None) -> float:
    return distance_point_to_path(tick.uav.gps_pos, waypoints)


@dataclass
class _FeatureModel:
    """Learned baseline for one scalar feature + its running CUSUM state."""
    mean: float = 0.0
    sigma: float = 1.0
    cusum: float = 0.0  # one-sided (upper) cumulative sum, reset on return-to-normal

    def standardise(self, value: float) -> float:
        return (value - self.mean) / self.sigma if self.sigma > 0 else 0.0


@dataclass
class AnomalyResult:
    is_anomaly: bool
    score: float                      # peak CUSUM across features (std units)
    reasons: list[str] = field(default_factory=list)
    features: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "is_anomaly": self.is_anomaly,
            "score": round(self.score, 3),
            "reasons": list(self.reasons),
            "features": self.features,
        }


class ResidualAnomalyDetector:
    """Deterministic learned change-detector on physics-consistency residuals.

    Usage:
        det = ResidualAnomalyDetector()
        det.fit(normal_ticks, waypoints)        # learn baseline from normal ops
        res = det.update(tick, waypoints)       # per-tick, stateful CUSUM
    """

    FEATURES = ("gps_ins_residual_m", "waypoint_deviation_m",
                "c2_latency_residual_ms", "sensor_skew_residual_ms")

    def __init__(self, slack_k: float = DEFAULT_SLACK_K, threshold_h: float = DEFAULT_THRESHOLD_H):
        self.slack_k = slack_k
        self.threshold_h = threshold_h
        self._models: dict[str, _FeatureModel] = {}
        self._fitted = False
        self._fit_n = 0
        self.fit_integrity_ok = True
        self.fit_rejected_features: list[str] = []

    # ------------------------------------------------------------------ fit
    def _extract(self, tick: MissionTick, waypoints) -> dict[str, float]:
        return {
            "gps_ins_residual_m": _gps_ins_residual_m(tick),
            "waypoint_deviation_m": _waypoint_deviation_m(tick, waypoints),
            # G3: also monitor C2 + sensor sub-threshold drift (one-sided: only worse-than-normal)
            "c2_latency_residual_ms": max(0.0, tick.c2.latency_ms - NOMINAL_C2_LATENCY_MS),
            "sensor_skew_residual_ms": max(0.0, abs(tick.sensor.timestamp_skew_ms) - NOMINAL_SENSOR_SKEW_MS),
        }

    def fit(self, normal_ticks: list[MissionTick], waypoints: list[Position] | None = None
            ) -> "ResidualAnomalyDetector":
        """Learn per-feature baseline mean/std from attack-free ("normal") ticks."""
        floors = {
            "gps_ins_residual_m": RESIDUAL_SIGMA_FLOOR_M,
            "waypoint_deviation_m": WAYPOINT_SIGMA_FLOOR_M,
            "c2_latency_residual_ms": C2_RESIDUAL_SIGMA_FLOOR_MS,
            "sensor_skew_residual_ms": SENSOR_RESIDUAL_SIGMA_FLOOR_MS,
        }
        cols: dict[str, list[float]] = {f: [] for f in self.FEATURES}
        for tk in normal_ticks:
            feats = self._extract(tk, waypoints)
            for f in self.FEATURES:
                cols[f].append(feats[f])
        self._models = {}
        self.fit_integrity_ok = True
        self.fit_rejected_features: list[str] = []
        for f in self.FEATURES:
            vals = cols[f] or [0.0]
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / len(vals)
            sigma = max(math.sqrt(var), floors[f])
            # anti-poisoning: a "normal" mean above the physical bound is not credible
            if mean > MAX_NOMINAL_MEAN[f]:
                self.fit_integrity_ok = False
                self.fit_rejected_features.append(f)
                mean = PHYSICS_PRIOR_MEAN[f]     # reject poisoned baseline
            self._models[f] = _FeatureModel(mean=mean, sigma=sigma, cusum=0.0)
        self._fitted = True
        self._fit_n = len(normal_ticks)
        return self

    # --------------------------------------------------------------- update
    def update(self, tick: MissionTick, waypoints: list[Position] | None = None) -> AnomalyResult:
        """Advance the CUSUM one tick and report whether an anomaly is flagged.

        Stateful: call once per tick in time order. A NOT-fitted detector is a
        safe no-op (never flags) so it can be dropped in without side effects.
        """
        if not self._fitted:
            return AnomalyResult(is_anomaly=False, score=0.0, reasons=[], features={})

        feats = self._extract(tick, waypoints)
        peak = 0.0
        reasons: list[str] = []
        detail: dict = {}
        flagged = False
        for f in self.FEATURES:
            m = self._models[f]
            z = m.standardise(feats[f])
            # one-sided upper CUSUM; only positive (worse-than-normal) drift matters
            m.cusum = max(0.0, m.cusum + z - self.slack_k)
            detail[f] = {"value": round(feats[f], 3), "z": round(z, 3),
                         "cusum": round(m.cusum, 3)}
            peak = max(peak, m.cusum)
            if m.cusum > self.threshold_h:
                flagged = True
                reasons.append(
                    f"{f} sustained drift: cusum={m.cusum:.1f} > h={self.threshold_h} "
                    f"(value={feats[f]:.1f}m, z={z:.1f})"
                )
                m.cusum = 0.0  # reset after alarm so recovery is detectable
        return AnomalyResult(is_anomaly=flagged, score=round(peak, 3),
                             reasons=reasons, features=detail)

    # --------------------------------------------------------------- audit
    def model_card(self) -> dict:
        """Reproducibility record for the evidence chain (NIST AI RMF)."""
        params = {
            "type": "one_sided_cusum_on_physics_residual",
            "slack_k": self.slack_k,
            "threshold_h": self.threshold_h,
            "fit_n": self._fit_n,
            "fit_integrity_ok": self.fit_integrity_ok,
            "fit_rejected_features": list(self.fit_rejected_features),
            "baseline": {f: {"mean": round(m.mean, 4), "sigma": round(m.sigma, 4)}
                         for f, m in self._models.items()},
        }
        blob = json.dumps(params, sort_keys=True, separators=(",", ":"))
        params["model_hash"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
        return params
