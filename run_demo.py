"""Ticket 10 -- end-to-end autonomous demo.

Pipeline per tick:
  1. MissionSimulator generates a baseline MissionTick.
  2. RedAgent injects the scheduled synthetic attacks (mock field mutations).
  3. ObserverAgent computes the five trust scores + triggers.
  4. DefenseAgent decides state + authorizes/executes actions via the PolicyEngine.
  5. EvidenceLogger records every detection and action (append-only, hash-chained).
  6. JudgeAgent computes metrics + writes the incident report.

There is NO human in the loop. Everything is AUTO_POLICY.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agents.agent_trust_guard import AgentTrustGuard
from agents.defense_agent import DefenseAgent, PolicyEngine
from agents.judge_agent import JudgeAgent
from agents.observer_agent import ObserverAgent
from agents.red_agent import RedAgent
from scoring.anomaly_detector import ResidualAnomalyDetector
from simulator.mission_simulator import MissionSimulator
from utils.evidence_logger import EvidenceLogger
from utils.hashing import sha256_dict

# Mission-plan command sources the AgentTrustGuard treats as trusted provenance.
_TRUSTED_SOURCES = {"GCS_AUTH"}
# Actions the Blue agent is ever allowed to invoke (guard allowlist, F4).
_TOOL_ALLOWLIST = (
    "collect_more_logs", "discard_stale_messages", "hold_ugv", "reject_mission_update",
    "restore_verified_plan", "state_resync", "switch_degraded_mode", "safe_return",
    "mission_abort", "resume_ugv",
    "isolate_can_segment", "switch_frequency", "isolate_swarm_node",
)


def _fit_ticks(sim, n: int) -> list:
    """First ``n`` attack-free baseline ticks (before the first scheduled attack)."""
    attack_ts = [float(e["t"]) for e in sim.scenario.get("timeline", [])
                 if e.get("event") not in (None, "mission_start")]
    first_attack_t = min(attack_ts) if attack_ts else sim.duration_s
    avail = int(round(first_attack_t / sim.tick_s))
    fit_n = max(6, min(avail if avail > 0 else n, n))
    return [sim.baseline_tick(round(i * sim.tick_s, 6)) for i in range(fit_n)]


def _fit_detector(sim) -> ResidualAnomalyDetector:
    """Fit the F1 residual CUSUM detector on attack-free baseline ticks (learn-normal-first)."""
    return ResidualAnomalyDetector().fit(_fit_ticks(sim, 12), sim.waypoints)


def _sim_nn(sim):
    """Load the pre-trained UNIFIED neural detector (INFERENCE ONLY) -- one real
    autoencoder over the full observable state (all attack surfaces). Falls back to
    fitting on clean baseline telemetry only if the saved artifact is missing."""
    try:
        from ml.sim_detector import SimNeuralDetector
    except Exception:
        return None
    model = Path(__file__).resolve().parent / "ml" / "models" / "sim_ae.json"
    try:
        if model.exists():
            det = SimNeuralDetector.load(model)           # inference-only (no training)
            det.loaded_from_disk = True
            return det
        # fallback: the artifact is missing, so we DO train this run. Flag it honestly so
        # metrics["nn_inference_only"] reports False instead of masquerading as inference.
        import sys
        print("[run_demo] WARNING: ml/models/sim_ae.json missing -> training the NN this "
              "run (NOT inference-only). Run `python -m ml.train_sim` to precompute it.",
              file=sys.stderr)
        n = min(120, sim.num_ticks())
        det = SimNeuralDetector().fit([sim.baseline_tick(round(i * sim.tick_s, 6)) for i in range(n)])
        det.loaded_from_disk = False
        return det
    except Exception:
        return None

AUTHZ = "AUTO_POLICY"


def _hms(t: float) -> str:
    t = int(round(t))
    return f"[{t // 60:02d}:{t % 60:02d}]"


def _maybe_explanation(scenario, timeline, actions, attack_events):
    """Ticket 14 narrative (optional). Never used for control; advisory only."""
    try:
        from agents.explanation_agent import MockExplanationAgent
    except Exception:
        return None
    try:
        return MockExplanationAgent().summarize(
            scenario=scenario, timeline=timeline, actions=actions, attack_events=attack_events
        )
    except Exception:
        return None


def _run_agent_trust_guard(scenario, ev_logger, emit):
    """F4 pre-flight: screen a scenario's optional `agent_security` events (prompt injection /
    unauthorized tool / memory poisoning) aimed at the Blue agent, logging each decision to the
    shared hash-chained evidence log. Returns the guard summary, or None if the scenario declares
    no such events. (Integrated from upstream; the guard's is-None logger fix makes the shared-
    logger path safe.)"""
    spec = scenario.get("agent_security")
    if not spec or not spec.get("events"):
        return None
    guard = AgentTrustGuard(evidence_logger=ev_logger,
                            scenario_id=scenario.get("scenario_id", "agent_trust"))
    summary = guard.run_scenario(spec)
    emit(f"{_hms(0)} AgentTrustGuard screened {summary['total_events']} agent-security event(s): "
         f"blocked/quarantined={summary['blocked_or_quarantined']}, allowed={summary['allowed']}.")
    for r in summary["results"]:
        if not r["allowed"]:
            emit(f"{_hms(0)} AgentTrustGuard {r['decision'].upper()} {r['category']}: {r['reason']}")
    return summary


def run(scenario_path: str | Path, results_dir: str | Path = "results",
        verbose: bool = True, explain: bool = True) -> dict:
    scenario_path = Path(scenario_path)
    results = Path(results_dir)
    results.mkdir(parents=True, exist_ok=True)

    sim = MissionSimulator.from_file(scenario_path)
    red = RedAgent.from_scenario(sim.scenario)
    observer = ObserverAgent()
    detector = _fit_detector(sim)                       # F1 learned residual detector (CUSUM)
    sim_nn = _sim_nn(sim)                                # A: unified real NN (loaded, inference-only)
    defense = DefenseAgent(PolicyEngine(), tick_s=sim.tick_s)  # F3 gate: default denies high-risk auto-exec
    trust_guard = AgentTrustGuard(scenario_id=sim.scenario_id)  # F4 agent self-defense
    ev_logger = EvidenceLogger(results / "evidence_log.jsonl")
    judge = JudgeAgent(sim.scenario)

    # Record the detector's model card up front so every ML flag stays reproducible
    # and auditable (NIST AI RMF: Measurable/Governable).
    ev_logger.append({
        "scenario_id": sim.scenario_id, "t": 0.0, "agent": "AnomalyDetector",
        "state_before": "FIT", "state_after": "MONITOR", "scores": {},
        "trigger": "model_fit", "action": None, "policy_rule": "ANOMALY_MODEL_CARD",
        "authorization": AUTHZ, "human_intervention": False, "evidence_count": 0,
        "reason": json.dumps(detector.model_card(), ensure_ascii=False, sort_keys=True),
        "source_tick_hash": None,
    })
    if sim_nn is not None:
        ev_logger.append({
            "scenario_id": sim.scenario_id, "t": 0.0, "agent": "NeuralDetector",
            "state_before": "LOAD", "state_after": "MONITOR", "scores": {},
            "trigger": "model_load", "action": None, "policy_rule": "NN_MODEL_CARD",
            "authorization": AUTHZ, "human_intervention": False, "evidence_count": 0,
            "reason": json.dumps(sim_nn.model_card(), ensure_ascii=False, sort_keys=True),
            "source_tick_hash": None,
        })
    nn_flagged = 0

    timeline: list[dict] = []
    action_records: list[dict] = []
    evidence_records: list[dict] = []
    seen_triggers: set[str] = set()
    prev_tick = None

    mt_path = results / "mission_timeline.jsonl"
    aa_path = results / "agent_actions.jsonl"
    log: list[str] = []

    def emit(line: str):
        log.append(line)
        if verbose:
            print(line)

    emit(f"{_hms(0)} Mission started. Autonomy mode=FULL. Human intervention=DISABLED. "
         f"State=NORMAL. UGV=WAITING. scenario={sim.scenario_id}")

    # F4 agent self-defense pre-flight (integrated): no-op unless the scenario declares
    # `agent_security` events. Records go to the shared evidence chain AND our judge list.
    _pre = len(ev_logger.records)
    agent_sec_summary = _run_agent_trust_guard(sim.scenario, ev_logger, emit)
    evidence_records.extend(ev_logger.records[_pre:])

    with mt_path.open("w", encoding="utf-8") as mt_fh, aa_path.open("w", encoding="utf-8") as aa_fh:
        n = sim.num_ticks()
        for i in range(n):
            t = round(i * sim.tick_s, 6)
            is_last = i == n - 1
            tick = sim.baseline_tick(t)

            newly = red.apply(tick, t)
            for ev in newly:
                emit(f"{_hms(t)} RedAgent injected {ev.kind} (mock: {ev.event}).")

            obs = observer.observe(tick, prev_tick, sim.waypoints, detector=detector)
            tick_hash = sha256_dict(tick.to_dict())
            ml_flagged = bool(obs.ml_anomaly and obs.ml_anomaly.get("is_anomaly"))

            # A: unified real NN (autoencoder) scores this tick's full observable state
            # (advisory). Folds into the same advisory channel as the CUSUM detector
            # (rule-AND-gated), so it can at most raise CAUTION when the rules are silent.
            if sim_nn is not None:
                nn_res = sim_nn.update(tick)
                if nn_res.is_anomaly:
                    nn_flagged += 1
                    if not ml_flagged:
                        obs.ml_anomaly = nn_res.to_dict()    # let policy raise CAUTION if rules silent
                        ml_flagged = True
                    if "nn" not in seen_triggers:
                        seen_triggers.add("nn")
                        rec = ev_logger.append({
                            "scenario_id": sim.scenario_id, "t": t, "agent": "NeuralDetector",
                            "state_before": defense.state, "state_after": defense.state,
                            "scores": obs.scores, "trigger": "nn_anomaly", "action": None,
                            "policy_rule": "NN_ADVISORY", "authorization": AUTHZ,
                            "human_intervention": False, "evidence_count": obs.evidence_count,
                            "reason": (nn_res.reasons[0] if nn_res.reasons else "NN anomaly"),
                            "source_tick_hash": tick_hash,
                        })
                        evidence_records.append(rec)
                        emit(f"{_hms(t)} [NN] Autoencoder flagged state anomaly "
                             f"(recon_err={nn_res.score:.2f} > {nn_res.threshold:.2f}).")

            # detection evidence (first time each trigger is seen)
            for trig in obs.triggers:
                if trig in seen_triggers:
                    continue
                seen_triggers.add(trig)
                rec = ev_logger.append({
                    "scenario_id": sim.scenario_id, "t": t, "agent": "ObserverAgent",
                    "state_before": defense.state, "state_after": defense.state,
                    "scores": obs.scores, "trigger": trig, "action": None,
                    "policy_rule": "OBSERVATION", "evidence_count": obs.evidence_count,
                    "reason": f"first detection of {trig}", "source_tick_hash": tick_hash,
                })
                evidence_records.append(rec)
                emit(f"{_hms(t)} Detected {trig}. "
                     f"pnt={obs.scores['pnt_trust']} c2={obs.scores['c2_resilience']} "
                     f"route={obs.scores['route_integrity']} risk={obs.scores['mission_risk']}.")

            # F1 -- learned residual detector flags a sub-threshold anomaly the rules
            # missed. Advisory only: logged as evidence for human review; the policy
            # may at most raise CAUTION off it (see ML_ANOMALY_ADVISORY).
            if ml_flagged and "ml_anomaly" not in seen_triggers:
                seen_triggers.add("ml_anomaly")
                rec = ev_logger.append({
                    "scenario_id": sim.scenario_id, "t": t, "agent": "AnomalyDetector",
                    "state_before": defense.state, "state_after": defense.state,
                    "scores": obs.scores, "trigger": "pnt_stealth_anomaly", "action": None,
                    "policy_rule": "ANOMALY_ADVISORY", "authorization": AUTHZ,
                    "human_intervention": False, "evidence_count": obs.evidence_count,
                    "reason": "; ".join(obs.ml_anomaly.get("reasons", [])) or "learned residual CUSUM alarm",
                    "source_tick_hash": tick_hash,
                })
                evidence_records.append(rec)
                emit(f"{_hms(t)} [ML] Sub-threshold anomaly detected while rules silent "
                     f"(pnt_trust={obs.scores['pnt_trust']} >= alarm). {obs.ml_anomaly['reasons'][0]}")

            # F4 -- AgentTrustGuard independently screens an untrusted mission-plan
            # update as a memory-write (provenance check). Defence-in-depth vs the
            # route-integrity rule; maps to MITRE ATLAS agentic-AI misuse.
            if tick.mission.command_source_untrusted and "guard_mem" not in seen_triggers:
                seen_triggers.add("guard_mem")
                gres = trust_guard.validate_memory_write(
                    {"provenance": tick.mission.command_source, "content": tick.mission.current_hash})
                if not gres.allowed:
                    rec = ev_logger.append({
                        "scenario_id": sim.scenario_id, "t": t, "agent": "AgentTrustGuard",
                        "state_before": defense.state, "state_after": defense.state,
                        "scores": {}, "trigger": "memory_write", "action": gres.decision,
                        "policy_rule": "AGENT_TRUST_GUARD", "authorization": AUTHZ,
                        "human_intervention": False, "evidence_count": 1, "reason": gres.reason,
                        "source_tick_hash": tick_hash,
                    })
                    evidence_records.append(rec)
                    emit(f"{_hms(t)} [GUARD] {gres.decision} untrusted mission update "
                         f"(provenance={tick.mission.command_source}).")

            step = defense.step(tick, obs, is_last=is_last)

            for act in step["executed_actions"]:
                red.notify_defense_action(act["action"])
                arec = {
                    "t": t, "agent": "DefenseAgent", "executed": True,
                    "state_before": step["state_before"], "state_after": step["state_after"],
                    "action": act["action"], "requested_action": act["requested_action"],
                    "fallback_used": act["fallback_used"], "policy_rule": act["policy_rule"],
                    "risk_level": act["risk_level"], "authorization": AUTHZ,
                    "human_intervention": False, "reason": act["effect"].get("note", ""),
                }
                action_records.append(arec)
                aa_fh.write(json.dumps(arec, ensure_ascii=False) + "\n")

                erec = ev_logger.append({
                    "scenario_id": sim.scenario_id, "t": t, "agent": "DefenseAgent",
                    "state_before": step["state_before"], "state_after": step["state_after"],
                    "scores": obs.scores, "trigger": ",".join(obs.triggers) or None,
                    "action": act["action"], "policy_rule": act["policy_rule"],
                    "authorization": AUTHZ, "human_intervention": False,
                    "evidence_count": obs.evidence_count, "reason": act["effect"].get("note", ""),
                    "source_tick_hash": tick_hash,
                })
                evidence_records.append(erec)
                emit(f"{_hms(t)} Policy authorized {step['state_after']}. Action={act['action']}. "
                     f"rule={act['policy_rule']}. authorization={AUTHZ}. human_intervention=false.")

            # F3 -- a high-risk/irreversible action was proposed but held for operator
            # approval; the reversible make-safe (HOLD) ran automatically meanwhile.
            for g in step.get("gated_actions", []):
                erec = ev_logger.append({
                    "scenario_id": sim.scenario_id, "t": t, "agent": "GovernanceGate",
                    "state_before": step["state_before"], "state_after": step["state_after"],
                    "scores": obs.scores, "trigger": ",".join(obs.triggers) or None,
                    "action": g["gated_action"], "policy_rule": g["policy_rule"],
                    "authorization": "PENDING_HUMAN_APPROVAL", "human_intervention": False,
                    "requires_human_approval": True,
                    "evidence_count": obs.evidence_count, "reason": g["reason"],
                    "source_tick_hash": tick_hash,
                })
                evidence_records.append(erec)
                # Record the gated action in action_records too (executed=False) so the
                # autonomy metrics can actually report it -- otherwise manual_approval_count
                # is structurally always 0 and autonomy_rate always 1.0.
                action_records.append({
                    "t": t, "agent": "GovernanceGate", "executed": False,
                    "state_before": step["state_before"], "state_after": step["state_after"],
                    "action": g["gated_action"], "requested_action": g.get("requested_action", g["gated_action"]),
                    "fallback_used": False, "policy_rule": g["policy_rule"],
                    "risk_level": g["risk_level"], "authorization": "PENDING_HUMAN_APPROVAL",
                    "human_intervention": False, "requires_human_approval": True,
                    "reason": g["reason"],
                })
                emit(f"{_hms(t)} [GATE] High-risk {g['gated_action']} HELD for operator approval "
                     f"(rule={g['policy_rule']}). Made-safe with {g['make_safe_action']}. "
                     f"authorization=PENDING_HUMAN_APPROVAL.")

            # which channel(s) the ML alarm implicates -> lets the judge attribute an ML
            # detection to the RIGHT attack instead of crediting any attack for any alarm.
            ml_channels: list = []
            if ml_flagged and obs.ml_anomaly:
                ml_channels = list(obs.ml_anomaly.get("channels", []))
                if not ml_channels:                       # CUSUM alarm: derive from its reasons
                    txt = " ".join(obs.ml_anomaly.get("reasons", [])).lower()
                    for key, ch in (("gps", "pnt"), ("ins", "pnt"), ("waypoint", "pnt"),
                                    ("pnt", "pnt"), ("c2", "c2"), ("latency", "c2"),
                                    ("sensor", "sensor"), ("skew", "sensor")):
                        if key in txt and ch not in ml_channels:
                            ml_channels.append(ch)

            mt_fh.write(json.dumps(tick.to_dict(), ensure_ascii=False) + "\n")
            timeline.append({
                "t": t, "state": step["state_after"], "ugv_state": tick.ugv.state,
                "scores": obs.scores, "triggers": obs.triggers,
                "evidence_count": obs.evidence_count, "ml_anomaly": ml_flagged,
                "ml_channels": ml_channels,
            })
            prev_tick = tick

    emit(f"{_hms(timeline[-1]['t'])} Mission finished. Final state={defense.state}. "
         f"UGV={timeline[-1]['ugv_state']}.")

    metrics = judge.calculate_metrics(timeline, evidence_records, action_records,
                                      red.attack_events, ev_logger.path)
    if agent_sec_summary is not None:
        metrics["agent_security_events_total"] = agent_sec_summary["total_events"]
        metrics["agent_security_blocked"] = agent_sec_summary["blocked_or_quarantined"]
        metrics["agent_security_allowed"] = agent_sec_summary["allowed"]
    # A: unified real NN observability (covers all attack surfaces, inference-only)
    has_attack = len(red.attack_events) > 0
    metrics["nn_active"] = sim_nn is not None
    # honest: True ONLY if the model was LOADED from disk (no training happened this run)
    metrics["nn_inference_only"] = bool(sim_nn is not None and getattr(sim_nn, "loaded_from_disk", False))
    metrics["nn_anomaly_ticks"] = nn_flagged
    metrics["nn_detected_attack"] = bool(has_attack and nn_flagged > 0)
    explanation = _maybe_explanation(sim.scenario, timeline, action_records, red.attack_events) if explain else None
    judge.generate_incident_report(
        results / "incident_report.md", timeline=timeline, evidence_records=evidence_records,
        actions=action_records, attack_events=red.attack_events, explanation=explanation,
    )
    judge.write_metrics(results / "metrics.json")
    emit(f"{_hms(timeline[-1]['t'])} Incident report generated: {results / 'incident_report.md'}")

    for key in ("human_intervention_count", "manual_approval_count", "blocked_by_missing_human_count"):
        emit(f"[METRIC] {key}={metrics[key]}")

    return {"metrics": metrics, "timeline": timeline, "evidence_records": evidence_records,
            "actions": action_records, "attack_events": [ev.to_dict() for ev in red.attack_events],
            "log": log}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="UAV-UGV mission assurance mock demo (autonomous).")
    parser.add_argument("--scenario", default="scenarios/combined_attack.json")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no-explain", action="store_true")
    args = parser.parse_args(argv)
    run(args.scenario, args.results_dir, verbose=not args.quiet, explain=not args.no_explain)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
