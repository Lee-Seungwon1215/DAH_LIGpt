"""F1 -- learned residual anomaly detector tests."""
from __future__ import annotations

from pathlib import Path

from agents.observer_agent import ObserverAgent
from agents.red_agent import RedAgent
from scoring.anomaly_detector import ResidualAnomalyDetector
from simulator.mission_simulator import MissionSimulator
from simulator.models import create_nominal_tick

SCEN_DIR = Path(__file__).resolve().parent.parent / "scenarios"


def _fit_on_nominal(n=12):
    ticks = [create_nominal_tick(float(i)) for i in range(n)]
    return ResidualAnomalyDetector().fit(ticks), ticks


def test_unfitted_detector_is_noop():
    det = ResidualAnomalyDetector()
    res = det.update(create_nominal_tick(0.0))
    assert res.is_anomaly is False and res.score == 0.0


def test_no_alarm_on_nominal_flight():
    det, _ = _fit_on_nominal()
    # replay clean nominal ticks -> the CUSUM must never fire
    for i in range(30):
        res = det.update(create_nominal_tick(float(i)))
        assert res.is_anomaly is False


def test_detects_sustained_sub_threshold_bias():
    """A steady ~2.5 m GPS/INS residual (below the 3 m rule warn) must be caught."""
    det, _ = _fit_on_nominal()
    fired_at = None
    for i in range(20):
        tick = create_nominal_tick(float(i))
        # inject a sustained lateral bias that keeps the rule silent
        from simulator.attack_injector import AttackInjector
        AttackInjector.apply_pnt_bias(tick, 2.5, 1.0)
        res = det.update(tick)
        if res.is_anomaly and fired_at is None:
            fired_at = i
    assert fired_at is not None, "detector never flagged a sustained sub-threshold bias"
    assert fired_at <= 6, "detection took too long for a clear sustained bias"


def test_fit_window_integrity_rejects_poisoned_baseline():
    """G2 fix: an attack present during 'learn normal' must not blind the detector."""
    from simulator.attack_injector import AttackInjector
    poisoned = []
    for i in range(12):
        tk = create_nominal_tick(float(i))
        AttackInjector.apply_pnt_bias(tk, 2.5, 1.0)   # poison the fit window
        poisoned.append(tk)
    det = ResidualAnomalyDetector().fit(poisoned)
    # the poisoned baseline is rejected via the physics prior
    assert det.fit_integrity_ok is False
    assert "gps_ins_residual_m" in det.model_card()["fit_rejected_features"]
    assert det.model_card()["baseline"]["gps_ins_residual_m"]["mean"] == 0.0
    # and it still catches the real sustained attack despite the poisoning attempt
    fired = False
    for i in range(15):
        tk = create_nominal_tick(float(i))
        AttackInjector.apply_pnt_bias(tk, 2.5, 1.0)
        if det.update(tk).is_anomaly:
            fired = True
    assert fired is True


def test_clean_fit_window_passes_integrity():
    det, _ = _fit_on_nominal()
    assert det.fit_integrity_ok is True
    assert det.model_card()["fit_rejected_features"] == []


def test_model_card_is_reproducible_and_hashed():
    det, _ = _fit_on_nominal()
    card = det.model_card()
    assert card["type"].startswith("one_sided_cusum")
    assert "model_hash" in card and len(card["model_hash"]) == 16
    # same fit data -> same hash (determinism / auditability)
    det2, _ = _fit_on_nominal()
    assert det2.model_card()["model_hash"] == card["model_hash"]


def test_rules_stay_silent_but_ml_fires_on_stealth_scenario():
    sim = MissionSimulator.from_file(SCEN_DIR / "stealth_pnt_drift.json")
    red = RedAgent.from_scenario(sim.scenario)
    obs = ObserverAgent()
    det = ResidualAnomalyDetector().fit(
        [sim.baseline_tick(round(i * sim.tick_s, 6)) for i in range(12)], sim.waypoints)

    rule_pnt_fired = False
    ml_fired = False
    prev = None
    for i in range(sim.num_ticks()):
        t = round(i * sim.tick_s, 6)
        tick = sim.baseline_tick(t)
        red.apply(tick, t)
        o = obs.observe(tick, prev, sim.waypoints, detector=det)
        if "pnt_degradation" in o.triggers:
            rule_pnt_fired = True
        if o.ml_anomaly and o.ml_anomaly["is_anomaly"]:
            ml_fired = True
        prev = tick

    assert rule_pnt_fired is False, "rule fired -- stealth bias was NOT sub-threshold"
    assert ml_fired is True, "ML detector missed the stealth drift"
