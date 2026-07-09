"""Ticket 9 (+14) -- Markdown incident-report assembly.

Pure formatting: turns run data + metrics into a human-readable report. The optional
`explanation` (Ticket 14) is inserted as narrative only -- it never drives any action.
"""
from __future__ import annotations


def _hms(t: float) -> str:
    t = int(round(t))
    return f"{t // 60:02d}:{t % 60:02d}"


def build_incident_report(*, scenario: dict, metrics: dict, timeline: list[dict],
                          evidence_records: list[dict], actions: list[dict],
                          attack_events: list, explanation: str | None = None) -> str:
    scenario_id = scenario.get("scenario_id", "unknown")
    lines: list[str] = []
    a = lines.append

    a(f"# Incident Report — {scenario_id}")
    a("")
    a("> 본 프로토타입은 실제 RF 재밍이나 GNSS 위조 신호 송출을 수행하지 않는다. 모든 공격 효과는 "
      "Mock Simulator 내부의 telemetry / PNT / mission state 필드 변경으로만 모사한다.")
    a("")

    # 1. Scenario summary
    a("## 1. Scenario Summary")
    a("")
    a(f"- Scenario: `{scenario_id}` — {scenario.get('mission', 'n/a')}")
    a(f"- Seed: `{scenario.get('seed')}`  |  Duration: {scenario.get('duration_s')} s  "
      f"|  Tick: {scenario.get('tick_s')} s")
    a(f"- Mission completed: **{metrics.get('mission_completed')}**  |  "
      f"Recovery success: **{metrics.get('recovery_success')}**")
    a(f"- Autonomy: FULL — human intervention **DISABLED** "
      f"(`human_intervention_count = {metrics.get('human_intervention_count')}`)")
    a("")

    # optional LLM/mock narrative
    if explanation:
        a("## 1a. Narrative Summary (advisory only — not used for control)")
        a("")
        for para in explanation.strip().splitlines():
            a(para)
        a("")

    # 2. Attack timeline
    a("## 2. Attack Timeline (synthetic / mock)")
    a("")
    if attack_events:
        a("| t | event | kind | params |")
        a("|---:|---|---|---|")
        for ev in attack_events:
            params = ", ".join(f"{k}={v}" for k, v in ev.params.items())
            a(f"| {_hms(ev.t)} | {ev.event} | {ev.kind} | {params} |")
    else:
        a("_No attacks were injected in this scenario._")
    a("")

    # 3. Detection evidence
    a("## 3. Detection Evidence")
    a("")
    a(f"- Detected attack events: **{metrics.get('detected_attack_events')} / "
      f"{metrics.get('detected_attack_events', 0) + metrics.get('missed_attack_events', 0)}**  "
      f"(missed: {metrics.get('missed_attack_events')}, false positives: {metrics.get('false_positive_count')})")
    a(f"- Mean time to detect: {metrics.get('mean_time_to_detect_s')} s  |  "
      f"Mean time to respond: {metrics.get('mean_time_to_respond_s')} s")
    a("")
    detections = [r for r in evidence_records if r.get("agent") == "ObserverAgent"]
    if detections:
        a("| t | trigger | scores (pnt/c2/route/sensor/risk) |")
        a("|---:|---|---|")
        for r in detections:
            s = r.get("scores", {})
            a(f"| {_hms(r.get('t', 0))} | {r.get('trigger')} | "
              f"{s.get('pnt_trust')}/{s.get('c2_resilience')}/{s.get('route_integrity')}/"
              f"{s.get('sensor_consistency')}/{s.get('mission_risk')} |")
        a("")

    # 4. Policy actions
    a("## 4. Policy Actions (AUTO_POLICY)")
    a("")
    if actions:
        a("| t | state | action | rule | authorization | human |")
        a("|---:|---|---|---|---|---|")
        for act in actions:
            a(f"| {_hms(act.get('t', 0))} | {act.get('state_before')}→{act.get('state_after')} "
              f"| {act.get('action')} | {act.get('policy_rule')} | {act.get('authorization')} "
              f"| {act.get('human_intervention')} |")
    else:
        a("_No policy actions were required._")
    a("")

    # 5. Recovery result
    a("## 5. Recovery Result")
    a("")
    a(f"- UGV holds: {metrics.get('ugv_hold_count')}  |  UGV resumed: {metrics.get('ugv_resumed')}")
    a(f"- Suspicious command rejections: {metrics.get('suspicious_command_rejection_count')}  |  "
      f"Normal command preservation rate: {metrics.get('normal_command_preservation_rate')}")
    a(f"- Recovery time: {metrics.get('recovery_time_s')} s")
    states = " → ".join(_dedupe_states(timeline))
    a(f"- State path: `{states}`")
    a("")

    # 6. Metrics
    a("## 6. Metrics")
    a("")
    a("| metric | value |")
    a("|---|---|")
    for k, v in metrics.items():
        a(f"| {k} | {v} |")
    a("")

    # 7. Human intervention audit
    a("## 7. Human Intervention Audit")
    a("")
    a(f"- `human_intervention_count` = **{metrics.get('human_intervention_count')}**")
    a(f"- `manual_approval_count` = **{metrics.get('manual_approval_count')}**")
    a(f"- `blocked_by_missing_human_count` = **{metrics.get('blocked_by_missing_human_count')}**")
    a(f"- `unsafe_unapproved_action_count` = **{metrics.get('unsafe_unapproved_action_count')}**")
    a("- All actions authorized by deterministic Policy Engine (`authorization = AUTO_POLICY`).")
    a("")

    # 8. Reproducibility
    a("## 8. Reproducibility Information")
    a("")
    a(f"- Command: `python run_demo.py --scenario scenarios/{scenario_id}.json` (or the source scenario file)")
    a(f"- Deterministic seed: `{scenario.get('seed')}`")
    a(f"- Evidence log integrity (hash chain verified): **{metrics.get('evidence_log_complete')}**")
    a("- Artifacts: results/mission_timeline.jsonl, results/agent_actions.jsonl, "
      "results/evidence_log.jsonl, results/metrics.json, results/incident_report.md")
    a("")
    return "\n".join(lines)


def _dedupe_states(timeline: list[dict]) -> list[str]:
    out: list[str] = []
    for e in timeline:
        st = e.get("state")
        if st and (not out or out[-1] != st):
            out.append(st)
    return out
