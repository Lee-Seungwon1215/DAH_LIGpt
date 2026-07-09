"""S1-S3 tests: CAN bus, RF/comms link, and swarm consensus surfaces."""
from __future__ import annotations

import run_demo
from scoring.bus_integrity import compute_bus_integrity
from scoring.link_security import compute_link_security
from scoring.swarm_integrity import bft_tolerance, compute_swarm_integrity
from simulator.attack_injector import AttackInjector
from simulator.models import SwarmState, create_nominal_tick


# ---------------------------------------------------------------- scoring units
def test_nominal_new_channels_healthy():
    tick = create_nominal_tick(0.0)
    assert compute_bus_integrity(tick).score >= 95
    assert compute_link_security(tick).score >= 95
    # no swarm attached -> swarm integrity is a healthy no-op
    assert compute_swarm_integrity(tick).score == 100.0


def test_can_flood_and_replay_lower_bus_integrity():
    tick = create_nominal_tick(0.0)
    AttackInjector.apply_can_flood(tick, target_iat_ms=5.0, intensity=1.0)
    AttackInjector.apply_can_replay(tick, intensity=1.0)
    r = compute_bus_integrity(tick)
    assert r.score < 60
    assert tick.can.secoc_valid is False


def test_rf_jamming_lowers_link_security():
    tick = create_nominal_tick(0.0)
    base = compute_link_security(tick).score
    AttackInjector.apply_rf_jamming(tick, target_rssi_dbm=-95.0, noise_rise_db=30.0, intensity=1.0)
    r = compute_link_security(tick)
    assert r.score < base and r.score < 70
    assert tick.link.snr_db < 10


def test_mavlink_and_wifi_and_lte_lower_link_security():
    tick = create_nominal_tick(0.0)
    AttackInjector.apply_mavlink_injection(tick, unsigned_ratio=0.5, intensity=1.0)
    AttackInjector.apply_wifi_deauth(tick, deauth_rate_hz=8.0, intensity=1.0)
    AttackInjector.apply_lte_spoof(tick, intensity=1.0)
    assert compute_link_security(tick).score < 50


def test_bft_tolerance_bound():
    assert bft_tolerance(7) == 2       # 7 nodes tolerate 2 rogue (n>=3f+1)
    assert bft_tolerance(4) == 1
    assert bft_tolerance(1) == 0


def test_swarm_consensus_attack_breaks_bft():
    tick = create_nominal_tick(0.0)
    tick.swarm = SwarmState(node_count=7)
    AttackInjector.apply_swarm_consensus_attack(tick, rogue_nodes=3, intensity=1.0)
    r = compute_swarm_integrity(tick)
    assert tick.swarm.rogue_node_count == 3          # > tolerance 2
    assert r.score < 60


# ---------------------------------------------------------------- end-to-end
def _run(scn, tmp_path):
    return run_demo.run(f"scenarios/{scn}", results_dir=tmp_path, verbose=False)


def test_ugv_can_attack_detected_and_recovers(tmp_path):
    m = _run("ugv_can_attack.json", tmp_path)["metrics"]
    assert m["missed_attack_events"] == 0
    assert m["false_positive_count"] == 0
    assert m["mission_completed"] is True
    assert m["high_risk_auto_executed_without_approval"] == 0


def test_link_attack_all_detected_and_recovers(tmp_path):
    r = _run("link_attack.json", tmp_path)
    m = r["metrics"]
    assert m["detected_attack_events"] == 4 and m["missed_attack_events"] == 0
    assert m["false_positive_count"] == 0
    assert m["mission_completed"] is True
    assert "switch_frequency" in [a["action"] for a in r["actions"]]


def test_swarm_attack_detected_and_recovers(tmp_path):
    r = _run("swarm_attack.json", tmp_path)
    m = r["metrics"]
    assert m["missed_attack_events"] == 0
    assert m["false_positive_count"] == 0
    assert m["mission_completed"] is True
    assert "isolate_swarm_node" in [a["action"] for a in r["actions"]]


def test_new_channels_do_not_regress_clean_scenarios(tmp_path):
    # normal + combined must be unaffected by the new channels (all healthy)
    for scn in ("normal.json", "combined_attack.json"):
        m = _run(scn, tmp_path)["metrics"]
        assert m["false_positive_count"] == 0
        assert m["high_risk_auto_executed_without_approval"] == 0


# ------------------------------------------- unified real NN (A: live, inference-only)
def test_nn_is_loaded_inference_only(tmp_path):
    m = _run("normal.json", tmp_path)["metrics"]
    assert m["nn_active"] is True and m["nn_inference_only"] is True


def test_nn_no_false_positives_on_normal(tmp_path):
    """The unified NN must stay silent on a clean run (0 false positives)."""
    assert _run("normal.json", tmp_path)["metrics"]["nn_anomaly_ticks"] == 0


def test_nn_detects_every_attack_surface(tmp_path):
    """One learned model covers CAN, RF/link, swarm, mission-tamper -- not just one channel."""
    for scn in ("ugv_can_attack.json", "link_attack.json", "swarm_attack.json",
                "combined_attack.json", "unrecoverable_tamper.json"):
        m = _run(scn, tmp_path)["metrics"]
        assert m["nn_detected_attack"] is True, scn


def test_overwhelming_attack_recovers_without_stranding(tmp_path):
    """Broad 5-vector assault (integrated scenario): detect all, gate high-risk (F3), and
    de-escalate a held UGV through the MONITORED RECOVERY path -- so it is NEVER stranded
    HELD while the state is NORMAL. (It resumes only once RECOVERY_STABLE's health/stability
    condition holds; within this window it correctly stays in supervised RECOVERY. We assert
    the anti-stranding invariant, not a duration-tuned completion.)"""
    result = _run("overwhelming_attack.json", tmp_path)
    m = result["metrics"]
    assert m["detected_attack_events"] == 5 and m["missed_attack_events"] == 0
    assert m["high_risk_actions_gated"] >= 1
    assert m["high_risk_auto_executed_without_approval"] == 0
    assert m["false_positive_count"] == 0
    final = result["timeline"][-1]
    # the real fix: a held UGV is never left HELD in NORMAL (stranded)
    assert not (final["state"] == "NORMAL" and final["ugv_state"] == "HOLD")
    # held UGVs only ever sit in the monitored RECOVERY band (or have resumed)
    if final["ugv_state"] == "HOLD":
        assert final["state"] == "RECOVERY"


def test_stealth_can_caught_by_nn_not_rules(tmp_path):
    """Sub-threshold CAN drift: rule IDS silent, but the real NN flags it."""
    result = _run("stealth_can.json", tmp_path)
    m = result["metrics"]
    rule_triggers = {t for e in result["timeline"] for t in e["triggers"]}
    assert "can_bus_anomaly" not in rule_triggers     # rule stayed silent (sub-threshold)
    assert m["nn_anomaly_ticks"] > 0                  # the neural net caught it
    assert m["missed_attack_events"] == 0
    assert m["false_positive_count"] == 0
