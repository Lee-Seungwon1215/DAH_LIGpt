"""Narrated RED-vs-BLUE demonstration -- watch the whole exchange, tick by tick.

    ./.venv/bin/python demo.py                         # combined attack (default)
    ./.venv/bin/python demo.py scenarios/link_attack.json
    ./.venv/bin/python demo.py scenarios/stealth_can.json

Per tick it shows:
  [RED]        what the attacker injected + the actual data mutation
  [DATA IN]    the observable telemetry that enters the detectors
  [BLUE rules] rule/threshold trust scores + which triggers fired
  [BLUE NN]    the real autoencoder's reconstruction error + anomaly flag (inference)
  [BLUE CUSUM] the learned residual change-detector flag (gradual drift)
  [BLUE guard] AgentTrustGuard screening untrusted input (F4)
  [BLUE pol.]  policy state transition + rule + actions (or human-approval GATE)
  [RED react]  the attack effect being cleared/mitigated by a blue action
Then: run metrics + the LLM analysis (real Claude if ANTHROPIC_API_KEY is set, else fallback).

This drives the SAME components as run_demo.py -- it only adds commentary.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import os
from pathlib import Path

from agents.adaptive_red_agent import AdaptiveRedAgent, apply_channel
from agents.agent_trust_guard import AgentTrustGuard
from agents.defense_agent import DefenseAgent, PolicyEngine
from agents.llm_analysis_agent import LLMAnalystAgent
from agents.observer_agent import ObserverAgent
from agents.red_agent import RedAgent
from scoring.anomaly_detector import ResidualAnomalyDetector
from scoring.common import distance
from simulator.mission_simulator import MissionSimulator

C = {"red": "\033[91m", "blue": "\033[94m", "grn": "\033[92m", "ylw": "\033[93m",
     "dim": "\033[2m", "bold": "\033[1m", "0": "\033[0m"}


def col(k, s):
    return f"{C[k]}{s}{C['0']}"


def _load_nn():
    try:
        from ml.sim_detector import SimNeuralDetector
        p = Path(__file__).resolve().parent / "ml" / "models" / "sim_ae.json"
        return SimNeuralDetector.load(p) if p.exists() else None
    except Exception:
        return None


def _hms(t):
    t = int(round(t))
    return f"{t//60:02d}:{t%60:02d}"


def _data_line(tick):
    u, c, m, can, lk = tick.uav, tick.c2, tick.mission, tick.can, tick.link
    parts = [
        f"GPS-INS차이 {distance(u.gps_pos, u.ins_pos):.1f}m",
        f"통신지연 {c.latency_ms:.0f}ms", f"패킷손실 {c.packet_loss_window:.2f}",
        f"계획무결 {'정상' if not m.hash_mismatch else '위반'}", f"명령출처 {m.command_source}",
        f"CAN간격/전송률 {can.min_iat_ms:.1f}ms/{can.msg_rate_hz:.0f}Hz",
        f"무선SNR {lk.snr_db:.0f}dB",
    ]
    if tick.swarm is not None:
        parts.append(f"군집합의 {tick.swarm.consensus_agreement:.2f}")
    return "  ".join(parts)


# 시나리오별 "무엇을 시험하는지" (한글). 심사자가 무슨 상황인지 바로 알도록.
_SCEN_DESC = {
    "normal": "정상 임무 — 공격 없음. blue가 정상을 정상으로 보는지(오탐 0) 확인.",
    "combined_attack": "복합 공격 — 앞부분은 정상, 이후 GPS 스푸핑→C2 지연→패킷손실→미션변조 순차 주입.",
    "pnt_degradation": "GPS 드리프트 — 위성항법을 밀어 INS와 어긋나게 만드는 스푸핑.",
    "stealth_pnt_drift": "은밀 GPS 드리프트 — 규칙 임계값 바로 밑으로 유지(규칙 회피). 신경망/CUSUM이 잡는지.",
    "stealth_can": "은밀 CAN drift — 규칙 임계 밑 rate 상승(규칙 회피). 신경망이 잡는지.",
    "c2_latency_loss": "C2 통신 공격 — 지연·패킷손실.",
    "waypoint_mismatch": "미션계획 변조 — plan hash·명령출처 위변조.",
    "ugv_can_attack": "UGV 내부버스(CAN) 공격 — 고빈도 주입 + 리플레이(SecOC 실패).",
    "link_attack": "무선 링크 공격 — RF 재밍 + WiFi deauth + LTE 스푸핑 + MAVLink 무서명 주입.",
    "swarm_attack": "군집 합의 공격 — 위장노드가 BFT 허용치 초과.",
    "sensor_skew": "센서 공격 — 타임스탬프 스큐 + 신뢰도 저하.",
    "overwhelming_attack": "과부하 공격 — 5개 벡터 동시(GPS+C2+패킷+센서스큐+신뢰도).",
    "critical_no_recovery": "복구 불가 위험 — safe_return이 운용자 승인 대기로 보류되는지(F3).",
    "unrecoverable_tamper": "복구 불가 변조 — 검증백업 소진 → mission_abort 승인 대기(F3).",
}


# 전 기능 요약(인자 없이 demo.py 실행 시): 시나리오별 "무슨 공격→blue가 어떻게" 한 줄 요약.
_GROUPS = [
    ("정상 처리 (오탐 0인지)", ["normal"]),
    ("도메인별 탐지·대응", ["pnt_degradation", "c2_latency_loss", "waypoint_mismatch",
                              "sensor_skew", "ugv_can_attack", "link_attack", "swarm_attack"]),
    ("은밀 위협 (규칙이 못 잡는 걸 신경망/CUSUM이)", ["stealth_pnt_drift", "stealth_can"]),
    ("복합·과부하", ["combined_attack", "overwhelming_attack"]),
    ("거버넌스 (F3 고위험 승인 게이트)", ["critical_no_recovery", "unrecoverable_tamper"]),
]


def _legend():
    """출력에 나오는 용어를 데모 안에서 바로 설명 (물어볼 필요 없게)."""
    print(col("bold", "\n─ 용어 안내 (이 데모 출력을 읽는 법) ──────────────────────────────"))
    print(col("dim", "  · 한 tick 흐름: [공격] red가 무엇을 함 → [입력] 그 결과 측정값 →"))
    print(col("dim", "                 [규칙]·[신경망] blue 탐지 → [정책]·[대응] blue 조치"))
    print(col("dim", "  · 이상점수 : 신경망이 매긴 '정상과의 거리'(정상 데이터로 학습 후 복원해본 오차)."))
    print(col("dim", "              정상일 때 0.0~0.49 → 기준선 0.68 을 넘으면 '이상'으로 판정. 클수록 더 비정상."))
    print(col("dim", "  · 규칙     : 정해둔 임계값 기반 탐지(예: 통신지연 200ms 초과). 규칙O=걸림 / 규칙X=안 걸림."))
    print(col("dim", "  · 추세감시 : 규칙 임계값 아래에서 서서히 쌓이는 미세 변화를 잡는 보조 탐지."))
    print(col("dim", "  · 판정     : 정탐=공격을 공격으로(맞음) · 정상=정상을 정상으로(맞음) ·"))
    print(col("dim", "              오탐=정상을 공격으로(틀림) · 미탐=공격을 못 잡음(틀림)."))
    print(col("bold", "──────────────────────────────────────────────────────────────────"))


def _overview() -> int:
    import run_demo
    print(col("bold", "\n════════ 시나리오별 요약 — 전 기능 커버리지 ════════"))
    print(col("dim", "  blue가 정상은 정상으로(오탐0), 공격은 공격으로(미탐 낮게) 분류하는지"))
    print(col("dim", "  상세(tick 단위 AI 공방): ./.venv/bin/python demo.py --deep-red scenarios/<이름>.json\n"))
    for group, names in _GROUPS:
        print(col("bold", f"▶ {group}"))
        for n in names:
            r = run_demo.run(f"scenarios/{n}.json", results_dir="results", verbose=False)
            m = r["metrics"]
            det, miss, fp = m["detected_attack_events"], m["missed_attack_events"], m["false_positive_count"]
            nn, gated = m.get("nn_anomaly_ticks", 0), m.get("high_risk_actions_gated", 0)
            done = "완주" if m["mission_completed"] else "감시상태(미완주)"
            if det == 0 and miss == 0:
                body = f"공격 없음 · 오탐 {fp} · 신경망 {nn}틱"
                verdict = "✓ 정상을 정상으로" if fp == 0 else "⚠ 오탐"
            else:
                body = f"공격 {det+miss}건 중 탐지 {det} · 미탐 {miss} · 오탐 {fp} · 신경망 {nn}틱"
                verdict = "✓ 공격 탐지" if miss == 0 else f"△ 미탐 {miss}"
            gate = f" · 고위험 승인보류 {gated}건" if gated else ""
            atks = [e.get("event") for e in (r.get("attack_events") or []) if e.get("event")]
            acts, gated_acts = [], []           # 실행된 대응 vs 승인보류(미실행) 분리 — 정확성
            for x in (r.get("actions") or []):
                a = x.get("action")
                if a:
                    (gated_acts if x.get("executed") is False else acts).append(a)
            acts, gated_acts = list(dict.fromkeys(acts)), list(dict.fromkeys(gated_acts))
            print(col("blue", f"  · {n}") + col("dim", f"  — {_SCEN_DESC.get(n, '')}"))
            if atks:
                print(col("red", f"      공격: {', '.join(atks)}"))
            print(col("grn", f"      대응: {', '.join(acts) or '(조치 없음 — 정상)'}"))
            if gated_acts:
                print(col("ylw", f"      승인보류(미실행): {', '.join(gated_acts)}  ← 고위험, 운용자 승인 대기(F3)"))
            print(col("grn" if (fp == 0 and miss == 0) else "ylw", f"      판정: {verdict}  |  {body}{gate}  |  {done}"))
        print()
    from agents.agent_trust_guard import AgentTrustGuard
    import json as _json
    spec = _json.loads(Path("scenarios/agent_trust_attack.json").read_text(encoding="utf-8"))
    s = AgentTrustGuard(scenario_id="agent_trust").run_scenario(spec)
    print(col("bold", "▶ 에이전트 자기방어 (F4)"))
    print(col("blue", "  · agent_trust_attack") + col("dim", "  — 프롬프트 인젝션/무권한 툴/메모리 오염"))
    print(col("grn", f"      ✓ 차단  |  이벤트 {s['total_events']}건 중 차단/격리 "
                     f"{s['blocked_or_quarantined']} · 허용 {s['allowed']}  |  실제 툴 미실행"))
    print(col("bold", "\n════════ 상세 실행: demo.py [--deep-red] scenarios/<이름>.json ════════\n"))
    return 0


def _detail(scn, deep_red, rl_red, ai_red, ask_llm=True):
    try:
        sim = MissionSimulator.from_file(scn)
    except ValueError as e:
        print(col("ylw", f"\n  cannot run '{scn}' as a mission demo:\n  {e}\n"))
        return None
    red = RedAgent.from_scenario(sim.scenario)
    red_ai = AdaptiveRedAgent(prefer_llm=bool(os.environ.get("ANTHROPIC_API_KEY"))) if ai_red else None
    rl_policy, rl_label = None, ""
    md = Path(__file__).resolve().parent / "ml" / "models"
    if deep_red:
        from ml.rl_red_deep import DeepQRedPolicy
        rl_policy = DeepQRedPolicy.load(md / "red_dqn.json") if (md / "red_dqn.json").exists() else None
        rl_label = "TRAINED DEEP RL (DQN, continuous-state Q-network)"
    elif rl_red:
        from ml.rl_red import QRedPolicy
        rl_policy = QRedPolicy.load(md / "red_q.json") if (md / "red_q.json").exists() else None
        rl_label = "TRAINED RL (tabular Q-learning)"
    obs = ObserverAgent()
    cusum = ResidualAnomalyDetector().fit(
        [sim.baseline_tick(round(i * sim.tick_s, 6)) for i in range(12)], sim.waypoints)
    nn = _load_nn()
    guard = AgentTrustGuard(scenario_id=sim.scenario_id)
    defense = DefenseAgent(PolicyEngine(), tick_s=sim.tick_s)

    scn_key = Path(scn).stem
    print(col("bold", f"\n╔══ 사이버 공방 데모  ·  시나리오: {scn_key} ══╗"))
    print(col("bold", f"  ▶ 시험 내용: {_SCEN_DESC.get(scn_key, '(설명 없음)')}"))
    if rl_red:
        model_file = "red_dqn.json" if deep_red else "red_q.json"
        if rl_policy is not None:
            print(col("red", f"  공격자(Red): {rl_label} — 학습된 정책을 로드해 추론(데모 중 학습 안 함)"))
        else:
            trainer = "ml.rl_red_deep" if deep_red else "ml.rl_red"
            print(col("ylw", f"  공격자(Red): {rl_label} — 학습 가중치 없음. 먼저 학습: python -m {trainer}"))
    elif ai_red:
        llm = "LLM-guided" if red_ai.prefer_llm else "휴리스틱(키 없음)"
        print(col("red", f"  공격자(Red): 적응형 AI({llm}) — blue를 보고 공격 채널 선택·전환·에스컬레이션(학습 아님)"))
    else:
        plan = [f"t={e['t']:.0f}s {e['event']}" for e in sim.scenario.get("timeline", [])
                if e.get("event") not in (None, "mission_start")]
        print(col("red", "  공격자(Red): 스크립트 재생 — 공격 계획: ") + (", ".join(plan) or "없음(정상)"))
    print(col("blue", "  방어자(Blue): 규칙 탐지 + 신경망 탐지 + 추세감시 + 에이전트 보안 + 정책 대응"))
    print(col("dim", "  판정 표기: ✓정탐(공격→공격) · ✓정상(정상→정상) · ⚠오탐(정상→공격) · ✗미탐(공격→놓침)"))
    print(f"  신경망 탐지기: {'준비됨(학습된 모델 불러옴)' if nn else '없음'}   ·   길이 {sim.duration_s:.0f}s\n")
    blue_prev = {"scores": {k: 100.0 for k in       # all 7 keys the deep policy's state_vec reads
                 ("pnt_trust", "c2_resilience", "route_integrity", "sensor_consistency",
                  "bus_integrity", "link_security", "swarm_integrity")}}

    timeline, actions, events = [], [], []
    verdict_counts = {"정탐": 0, "오탐": 0, "미탐": 0, "정상": 0}   # ground-truth(tick.labels) vs blue 판정
    normal_detailed = 0                                          # 정상 tick도 앞 몇 개는 상세로 보여줌
    gated_all = []                                              # F3로 보류된 고위험 조치(후처리용)
    prev = None
    seen_guard = False
    n_ticks = min(sim.num_ticks(), 50) if (ai_red or rl_red) else sim.num_ticks()   # cap for readability
    # 학습형/적응형 red는 매 tick 공격하도록 훈련됨 -> 정상 구간이 안 보임. 시연을 위해
    # 앞 WARMUP 틱은 공격을 쉬게 해 '정상→정상'도 화면에 나오게 함(정책은 그대로, 시작만 지연).
    WARMUP = 8 if (ai_red or rl_red) else 0
    if WARMUP:
        print(col("dim", f"  (처음 {WARMUP}틱은 공격 없는 정상 구간 — blue가 정상을 정상으로 보는지 먼저 확인)\n"))
    for i in range(n_ticks):
        t = round(i * sim.tick_s, 6)
        is_last = i == n_ticks - 1
        tick = sim.baseline_tick(t)
        red_move = None
        rl_note = None
        newly = []
        if not (ai_red or rl_red):
            newly = red.apply(tick, t)
            for ev in newly:
                events.append(ev)
        elif i >= WARMUP:                                    # warm-up 이후에만 학습형 red 공격
            if rl_red and rl_policy is not None:
                ch, inten = rl_policy.act(blue_prev["scores"])   # LEARNED greedy action
                for c, x in rl_policy.active.items():            # persistent running campaign
                    apply_channel(tick, c, x)
                rl_note = f"[{rl_label.split('(')[0].strip()}] reinforce {ch}@{inten}  (active: {dict(rl_policy.active)})"
            elif ai_red:
                red_move = red_ai.decide(t, blue_prev)      # perceive prev blue state -> decide
                red_ai.apply(tick, red_move)                # act (mock mutation)

        o = obs.observe(tick, prev, sim.waypoints, detector=cusum)
        cusum_hit = bool(o.ml_anomaly and o.ml_anomaly.get("is_anomaly"))
        nn_res = nn.update(tick) if nn else None
        nn_hit = bool(nn_res and nn_res.is_anomaly)
        if nn_hit and not cusum_hit:
            o.ml_anomaly = nn_res.to_dict()

        # snapshot what the DETECTORS saw, BEFORE blue mitigation mutates the tick back
        data_in = _data_line(tick)
        guard_line = None
        if tick.mission.command_source_untrusted and not seen_guard:
            seen_guard = True
            g = guard.validate_memory_write(
                {"provenance": tick.mission.command_source, "content": tick.mission.current_hash})
            if not g.allowed:
                guard_line = (f"  [BLUE guard] AgentTrustGuard: {g.decision.upper()} untrusted mission "
                              f"update (provenance={tick.mission.command_source})  [MITRE ATLAS]")

        step = defense.step(tick, o, is_last=is_last)
        for a in step["executed_actions"]:
            actions.append({"t": t, **a})

        # ---- 정답(ground truth) vs blue 판정 ----
        labels = list(getattr(tick, "labels", []) or [])
        attack_active = bool(labels) or (red_move is not None) or (rl_note is not None)
        blue_flagged = bool(o.triggers) or nn_hit or cusum_hit
        if attack_active and blue_flagged:
            vname, vcol, vmark = "정탐", "grn", "✓ 정탐(공격→공격)"
        elif attack_active and not blue_flagged:
            vname, vcol, vmark = "미탐", "red", "✗ 미탐(공격을 놓침)"
        elif (not attack_active) and blue_flagged:
            vname, vcol, vmark = "오탐", "ylw", "⚠ 오탐(정상을 공격으로)"
        else:
            vname, vcol, vmark = "정상", "grn", "✓ 정상(정상→정상)"
        verdict_counts[vname] += 1

        # ---- 상세 블록으로 보여줄 만한 tick인가 ----
        interesting = bool(newly or red_move or rl_note or o.triggers or nn_hit or cusum_hit
                           or step["state_before"] != step["state_after"]
                           or step["executed_actions"] or step["gated_actions"])

        # 정상 tick도 앞 6개는 공격처럼 상세 로그(입력/규칙/신경망 → 정상)로 보여 줌.
        sample_normal = (not interesting) and (not attack_active) and normal_detailed < 6
        if not interesting and not sample_normal:
            gt = "공격중" if attack_active else "정상"
            print(col(vcol, f"  [{_hms(t)}] 실제:{gt:<4} → 판정: {vmark:<16}  위험도 {o.scores['mission_risk']:>3.0f}"))
        else:
            if sample_normal:
                normal_detailed += 1
            print(col("bold", f"\n──── {_hms(t)}  ")
                  + col(vcol, f"[판정: {vmark}]") + col("bold", " ────────────────────"))
            if rl_note is not None:
                print(col("red", f"  [공격]   {rl_note}"))
            if red_move is not None:
                print(col("red", f"  [공격]   채널={red_move.channel} 강도={red_move.intensity}  ·  \"{red_move.reason}\""))
            for ev in newly:
                print(col("red", f"  [공격]   {ev.event} 주입  {dict(ev.params)}"))
            gt = "공격중" if attack_active else "정상(공격 없음)"
            print(f"  [입력]   {data_in}   ← 실제: {gt}")
            trig = ", ".join(o.triggers) if o.triggers else "-"
            print(col("blue", f"  [규칙]   PNT={o.scores['pnt_trust']:.0f} C2={o.scores['c2_resilience']:.0f} "
                             f"ROUTE={o.scores['route_integrity']:.0f} SENSOR={o.scores['sensor_consistency']:.0f} "
                             f"BUS={o.scores['bus_integrity']:.0f} LINK={o.scores['link_security']:.0f} "
                             f"SWARM={o.scores['swarm_integrity']:.0f} 위험도={o.scores['mission_risk']:.0f}  ")
                  + col("ylw", f"트리거: {trig}"))
            if nn_res:
                tag = col("ylw", "이상 판정") if nn_hit else col("grn", "정상 판정")
                over = "초과" if nn_hit else "이하"
                print(f"  [신경망] 이상점수 {nn_res.score:.2f} (정상 기준선 {nn_res.threshold:.2f} {over}) → {tag}")
                if ai_red and nn_hit and red_move is not None and not red_move.perceived_detected:
                    print(col("grn", "           ↑ 신경망이 은밀히 포착 — red는 아직 안 걸린 줄 앎"))
            if cusum_hit:
                print(col("ylw", "  [추세감시] 규칙엔 안 걸리는 미세한 지속 변화를 감지(은밀 드리프트)"))
            if guard_line is not None:
                print(col("blue", "  [가드]   " + guard_line.split("] ", 1)[-1]))
            if step["state_before"] != step["state_after"]:
                print(col("blue", f"  [정책]   {step['state_before']} → {step['state_after']}  (규칙={step['policy_rule']})"))
            for a in step["executed_actions"]:
                fb = "  [대체]" if a["fallback_used"] else ""
                print(col("grn", f"  [대응]   {a['action']}  ({a['risk_level']}위험, {a['authorization']}){fb}"))
                before = {id(e): e.cleared for e in red.effects}
                red.notify_defense_action(a["action"])
                for e in red.effects:
                    if e.cleared and not before.get(id(e), False):
                        print(col("red", f"  [무력화] 공격 '{e.label}' 이(가) blue의 {a['action']}로 차단됨"))
            for g in step["gated_actions"]:
                gated_all.append(g)
                print(col("ylw", f"  [승인보류] 고위험 {g['gated_action']} → 운용자 승인 대기(PENDING_HUMAN_APPROVAL), "
                                 f"임시조치 {g['make_safe_action']}"))

        timeline.append({"t": t, "state": step["state_after"], "ugv_state": tick.ugv.state,
                         "scores": o.scores, "triggers": list(o.triggers)})
        blue_prev = {"scores": o.scores, "triggers": list(o.triggers),
                     "defense_state": step["state_after"], "nn_flagged": nn_hit}
        prev = tick

    # ---------------------------------------------------------------- wrap-up
    n_normal = verdict_counts["정상"] + verdict_counts["오탐"]
    n_attack = verdict_counts["정탐"] + verdict_counts["미탐"]
    print(col("bold", "\n╠══ 판정 요약 — blue가 정상/악성을 제대로 분류했나 ══╣"))
    print(col("grn" if verdict_counts["오탐"] == 0 else "ylw",
              f"  정상 구간: {n_normal:>3}틱  →  정상으로 봄 {verdict_counts['정상']}틱, "
              f"오탐(정상을 공격으로) {verdict_counts['오탐']}틱"))
    print(col("grn" if verdict_counts["미탐"] == 0 else "ylw",
              f"  공격 구간: {n_attack:>3}틱  →  공격으로 잡음 {verdict_counts['정탐']}틱, "
              f"미탐(놓침) {verdict_counts['미탐']}틱"))
    print(col("dim", "  ※ 정답은 시뮬레이터가 주입한 공격 라벨(tick.labels). 정상 구간을 정상으로 보므로 "
                     "'무조건 공격'이 아님."))

    final = timeline[-1]
    print(col("bold", f"\n╠══ 임무 종료  ·  최종 상태={final['state']}  ·  UGV={final['ugv_state']} ══╣"))
    # 회복탄력성(공격 후 원래 임무로 복귀) — 임무보증의 핵심 성과로 명시
    degraded = any(x["state"] not in ("NORMAL", "CAUTION") for x in timeline)
    attack_seen = (verdict_counts["정탐"] + verdict_counts["미탐"]) > 0   # 정답 라벨 기준 실제 공격 유무
    recovered = degraded and final["state"] == "NORMAL"
    completed = str(final["ugv_state"]) == "MISSION_COMPLETE"
    if not attack_seen:
        print(col("dim", "  회복탄력성: 공격 없음 — 정상 임무 수행(해당 없음)."))
    elif not degraded:
        print(col("grn", "  회복탄력성: 공격을 탐지했으나 CAUTION 수준에서 억제 — 상태 저하 없이 임무 지속 ✓"))
    elif recovered and completed:
        print(col("grn", "  회복탄력성: 공격으로 상태 저하됐다가 위협 무력화 후 정상 복귀 + UGV 임무 재개·완주 ✓"))
    elif recovered:
        print(col("grn", "  회복탄력성: 위협 무력화 후 정상 상태로 복귀 ✓ (UGV 임무 계속)"))
    else:
        print(col("ylw", "  회복탄력성: 아직 정상 미복귀 — 위협 지속 또는 고위험 조치 운용자 승인 대기(설계상 안전측 정지)."))
    if rl_red and rl_policy is not None:
        class _E:
            def __init__(s, ch):
                s.t, s.event, s.kind = 0.0, f"attack_{ch}", {
                    "pnt": "pnt_bias", "c2": "c2_latency", "can": "can_stealth",
                    "link": "rf_jamming", "sensor": "sensor_skew"}[ch]
        events = [_E(c) for c in rl_policy.active]
        print(col("red", f"  학습된 Red: 채널 {sorted(rl_policy.active)}를 공격(Q-테이블 그리디 정책)"))
    elif ai_red:
        events = red_ai.attack_events
        chans = [m.channel for m in red_ai.moves]
        switches = sum(1 for a, b in zip(chans, chans[1:]) if a != b)
        print(col("red", f"  적응형 Red: {len(red_ai.moves)}틱 공격, 채널 {sorted(set(chans))}, "
                         f"{switches}회 채널 전환(blue에 적응), {len(red_ai.burned)}개 채널 소진"))
    print(f"  총 공격 {len(events)}건   ·   blue 대응 {len(actions)}건   ·   고위험 승인보류 {defense.gated_high_risk_count}건")

    # ---- F3 보류 조치 후처리 (human-on-the-loop 라이프사이클 마무리) ----
    if gated_all:
        uniq = list({g["gated_action"]: g for g in gated_all}.values())
        print(col("bold", "\n╠══ 보류 조치 후처리 (고위험 조치는 사람이 승인해야 실행) ══╣"))
        print(col("dim", "  미션 중 고위험·되돌리기 어려운 조치는 자동 실행하지 않고 보류. 그 사이 UGV는 임시로 안전 정지."))
        for g in uniq:
            print(col("ylw", f"  · 보류됨: {g['gated_action']}  (지금은 {g['make_safe_action']}=임시 안전정지 중)"))
        print(col("grn", "  [운용자가 승인하면] → 보류됐던 조치를 실제 실행:"))
        for g in uniq:
            res = defense.apply_action(g["gated_action"], tick)
            print(col("grn", f"      ✓ {g['gated_action']} 실행 → {res.get('note', '실행됨')}"))
        print(col("dim", "  [운용자가 거부하면] → 임시 안전정지(HOLD) 그대로 유지. 자율 시스템이 독단으로 실행하지 않음."))
        print(col("dim", "  ※ 승인/거부는 미션 밖 사람의 결정 — 데모는 '승인했을 때' 결과를 예시로 보여줌."))

    print(col("bold", "\n╠══ 사고 분석 리포트 (LLM 자문) ══╣"))
    # The mission above ran entirely on LOCAL AI (NN detection + RL red) with no key.
    # Only THIS advisory report can use the real Claude LLM -- so ask for the key HERE, at
    # report time, instead of up front. Skipped automatically for non-interactive runs.
    if ask_llm and not os.environ.get("ANTHROPIC_API_KEY") and sys.stdin.isatty():
        import getpass
        print(col("dim", "  이 리포트는 실제 Claude LLM으로 작성할 수 있습니다(미션 자체는 키가 필요 없었음)."))
        try:
            key = getpass.getpass("  실제 리포트용 ANTHROPIC_API_KEY 입력(건너뛰려면 Enter): ").strip()
        except (EOFError, KeyboardInterrupt):
            key = ""
        if key:
            os.environ["ANTHROPIC_API_KEY"] = key
    res = LLMAnalystAgent(prefer_llm=True).analyze(
        scenario={"scenario_id": sim.scenario_id}, timeline=timeline,
        actions=actions, attack_events=events)
    real = res.source != "deterministic_fallback"
    print(col("grn" if real else "ylw",
              f"  출처: {res.source}  " + ("*** 실제 LLM(Claude) ***" if real
              else "*** 결정론 fallback — 키 미입력(실제 LLM 아님) ***")))
    print(f"  심각도={res.severity}  신뢰도={res.confidence}  "
          f"사람검토필요={res.human_review_required}  자문전용={res.advisory_only}")
    print(f"  MITRE ATT&CK/ATLAS: {', '.join(res.mitre_attack_ids)}")
    print(f"  요약: {res.campaign_summary}")
    print(f"  권고(자문): {', '.join(res.recommended_actions)}")
    if not real:
        print(col("dim", "\n  (결정론 fallback 표시. 실제 Claude 리포트를 원하면 위 프롬프트에 키 입력 또는 "
                         "ANTHROPIC_API_KEY export.)"))
    print(col("bold", "╚" + "═" * 60 + "╝\n"))
    stats = {"verdict": dict(verdict_counts), "final_state": final["state"]}
    if ai_red and red_ai is not None:
        chans = [m.channel for m in red_ai.moves]
        stats["switches"] = sum(1 for a, b in zip(chans, chans[1:]) if a != b)
        stats["channels"] = list(dict.fromkeys(chans))
    return stats


def _adaptive_overview(deep_red, rl_red, ai_red):
    import contextlib
    import io
    print(col("bold", "\n════════ 적응형 AI 공방(공방전) — 시나리오별 요약 ════════"))
    print(col("dim", "  red가 blue 탐지를 보고 채널을 바꿔가며 공격(pnt→c2→can→link→sensor)."))
    print(col("dim", "  ※ 적응형 red는 시나리오 스크립트와 무관하게 스스로 공격을 생성(각 미션 맥락에서 공방)."))
    print(col("dim", "  상세(tick 단위): ./.venv/bin/python demo.py --all --ai-red\n"))
    for _, names in _GROUPS:
        for n in names:
            if n == "normal":
                continue                        # 적응 red는 항상 공격 → '정상' 미션엔 해당 없음
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                st = _detail(f"scenarios/{n}.json", deep_red, rl_red, ai_red, ask_llm=False)
            if not st:
                continue
            v = st["verdict"]
            atk = v["정탐"] + v["미탐"]
            sw, ch = st.get("switches", 0), st.get("channels", [])
            print(col("blue", f"  · {n}"))
            print(col("red", f"      공격: {'→'.join(ch) or '-'}  ({sw}회 채널 전환 = blue 탐지에 적응)"))
            print(col("grn" if v["미탐"] == 0 else "ylw",
                      f"      판정: 공격 {atk}틱 → 탐지 {v['정탐']} · 미탐 {v['미탐']} · 정상구간 오탐 {v['오탐']}"))
    print(col("bold", "\n════════ 상세: demo.py --all --ai-red ════════\n"))
    return 0


def _chan_metric(tick, channel):
    """공격축이 실제로 바꾸는 텔레메트리 값 (숫자, 단위, 사람이 읽는 이름)."""
    if channel == "pnt":
        return (distance(tick.uav.gps_pos, tick.uav.ins_pos), "m", "GPS-INS 오차")
    if channel == "c2":
        return (tick.c2.latency_ms, "ms", "C2 지연")
    if channel == "can":
        return (tick.can.msg_rate_hz, "Hz", "CAN 전송률")
    if channel == "link":
        return (tick.link.snr_db, "dB", "링크 SNR")
    if channel == "sensor":
        return (tick.sensor.timestamp_skew_ms, "ms", "센서 시간오차")
    return (0.0, "", channel)


def _evasion_one(scn_name, channel, detail):
    """한 시나리오: 공격축은 고정, red가 blue 탐지 결과를 보고 '실제 데이터 값'을 다르게 변조해 회피 시도."""
    from agents.evasive_red_agent import EvasiveRedAgent
    sim = MissionSimulator.from_file(f"scenarios/{scn_name}.json")
    obs = ObserverAgent()
    cusum = ResidualAnomalyDetector().fit(
        [sim.baseline_tick(round(i * sim.tick_s, 6)) for i in range(12)], sim.waypoints)
    nn = _load_nn()
    defense = DefenseAgent(PolicyEngine(), tick_s=sim.tick_s)
    red = EvasiveRedAgent(channel=channel)
    prev, detected_last = None, False
    counts = {"탐지": 0, "회피": 0}
    vals = []
    base_num, unit, mname = _chan_metric(sim.baseline_tick(0.0), channel)
    warmup, n_ticks = 5, min(sim.num_ticks(), 45)
    if detail:
        print(col("bold", f"\n■ {scn_name} — 공격축 [{mname}] 고정, red가 blue 탐지 보고 이 값을 다르게 변조"))
        print(col("dim", f"    정상값 ≈ {base_num:.0f}{unit}.  red가 이 데이터를 바꿔가며 blue 탐지 회피를 시도한다."))
    for i in range(n_ticks):
        t = round(i * sim.tick_s, 6)
        tick = sim.baseline_tick(t)
        if i >= warmup:
            red.decide(detected_last, t)     # 직전 탐지 결과 보고 변조 조정
            red.apply(tick)                  # 실제 데이터 필드를 변조
        num, _, _ = _chan_metric(tick, channel)
        o = obs.observe(tick, prev, sim.waypoints, detector=cusum)
        cusum_hit = bool(o.ml_anomaly and o.ml_anomaly.get("is_anomaly"))
        nn_res = nn.update(tick) if nn else None
        nn_hit = bool(nn_res and nn_res.is_anomaly)
        defense.step(tick, o, is_last=(i == n_ticks - 1))
        blue_flagged = bool(o.triggers) or nn_hit or cusum_hit
        if i >= warmup:
            detected_last = blue_flagged
            counts["탐지" if blue_flagged else "회피"] += 1
            vals.append(num)
            if detail:
                mark = col("ylw", "🔴 blue 탐지") if blue_flagged else col("grn", "🟢 red 회피(못 잡음)")
                rule = "규칙:걸림" if o.triggers else "규칙:정상"
                nns = (f"이상점수 {nn_res.score:.1f}({'기준0.68 초과' if nn_hit else '기준0.68 이하'})"
                       if nn_res else "")
                nxt = "→ red 다음엔 더 약하게 변조" if blue_flagged else "→ red 다음엔 더 세게 변조"
                risk = o.scores.get("mission_risk", 0)
                print(f"  {_hms(t)}  {mname} {num:5.0f}{unit} (임무위험도 {risk:3.0f})  |  "
                      f"{rule}, {nns}  |  {mark}  {nxt}")
        prev = tick
    rng = f"{min(vals):.0f}~{max(vals):.0f}{unit}" if vals else "-"
    print(col("grn" if counts["회피"] == 0 else "ylw",
              f"  · {scn_name} [{mname}]: 정상 {base_num:.0f}{unit} → 공격값 {rng} 로 변조 조정  |  "
              f"blue 탐지 {counts['탐지']}틱 / red 회피(미탐) {counts['회피']}틱"))
    return counts


def _evasion(detail):
    from agents.evasive_red_agent import SCENARIO_CHANNEL
    print(col("bold", "\n════════ 회피형 AI 공방 — 5개 연속-텔레메트리 채널 (공격축 고정, 데이터 변조로 회피) ════════"))
    print(col("dim", "  red가 blue 탐지 결과를 보고 변조 값을 조정: 탐지되면 더 은밀히, 미탐이면 더 강하게 → 문턱 바로 밑 탐색."))
    print(col("dim", "  ※ 회피는 '연속 값을 조금씩 낮춰 문턱 밑으로 숨기기'가 되는 공격에만 성립 → 아래 5개 채널만 대상."))
    print(col("dim", "     나머지 10개 시나리오는 회피 개념이 성립하지 않음: 정상(1) · 같은 채널 중복(stealth_pnt/stealth_can, 2) ·"))
    print(col("dim", "     '전부 아니면 전무'형(hash변조·백업소진·군집BFT·에이전트공격, 4) · 다벡터 복합(combined 등, 3)."
                     + ("" if detail else "   상세: --evade --all") + "\n"))
    tot = {"탐지": 0, "회피": 0}
    for scn_name, channel in SCENARIO_CHANNEL.items():
        c = _evasion_one(scn_name, channel, detail)
        tot["탐지"] += c["탐지"]
        tot["회피"] += c["회피"]
    print(col("bold", f"\n  종합: blue 탐지 {tot['탐지']}틱 / red 회피 {tot['회피']}틱"))
    print(col("grn", "  · GPS·CAN: 정상 telemetry의 변동폭이 커서 red가 작은 변조를 그 안에 숨길 수 있음 → 은밀 구간 회피."))
    print(col("grn", "  · C2·RF·센서: 정상값이 매우 안정적이라 조금만 건드려도 blue NN이 바로 탐지 → red 회피 거의 불가."))
    print(col("bold", "  ⇒ 이 트레이드오프가 공격을 '어렵게' 만든다: 숨으면 위력이 약하고, 세게 하면 탐지·차단된다."))
    print(col("ylw", "     단 '무적'은 아니다(그러면 오히려 조작 의심) — GPS·CAN에선 red가 실제 회피(미탐)하고,"))
    print(col("ylw", "     탐지엔 지연이 있어 초기 몇 tick은 피해가 나며, 과부하·복구불가 시나리오에선 red가"))
    print(col("ylw", "     임무 중단을 강제한다(방어자에겐 비용). → 방어의 가치는 '무적'이 아니라"))
    print(col("bold", "     '공격 비용을 높이고(트레이드오프), 당해도 회복(원래 임무 복귀)한다'는 데 있다."))
    print(col("dim", "  ※ 단 '회피=무해'는 공격마다 다름: CAN·RF는 커야 위력(작으면 무의미)이지만, GPS 드리프트는"))
    print(col("dim", "     작아도 '지속'되면 위험 → 그건 per-tick 임계값이 아니라 추세감시(CUSUM)가 별도로 잡는다."))
    print(col("bold", "════════════════════════════════════════════════════════════\n"))
    return 0


def _run_15_detail(deep_red, rl_red, ai_red):
    """15개 시나리오를 각각 tick별 상세로 (14 미션 + F4)."""
    scns = [n for _, names in _GROUPS for n in names]
    for i, n in enumerate(scns):
        print(col("bold", f"\n{'━' * 66}\n■ 시나리오 {i + 1}/{len(scns) + 1}: {n}\n{'━' * 66}"))
        _detail(f"scenarios/{n}.json", deep_red, rl_red, ai_red, ask_llm=False)
    print(col("bold", f"\n{'━' * 66}\n■ 시나리오 {len(scns) + 1}/{len(scns) + 1}: agent_trust_attack (F4)\n{'━' * 66}"))
    from agents.agent_trust_guard import AgentTrustGuard
    spec = json.loads(Path("scenarios/agent_trust_attack.json").read_text(encoding="utf-8"))
    s = AgentTrustGuard(scenario_id="agent_trust").run_scenario(spec)
    print(col("grn", f"  ✓ 에이전트 공격 차단 — 이벤트 {s['total_events']}건 중 차단/격리 "
                     f"{s['blocked_or_quarantined']} · 허용 {s['allowed']} · 실제 툴 미실행\n"))


def main(argv):
    deep_red = "--deep-red" in argv
    rl_red = ("--rl-red" in argv or deep_red)
    ai_red = "--ai-red" in argv and not rl_red
    evade = "--evade" in argv
    all_mode = "--all" in argv
    args = [a for a in argv[1:] if not a.startswith("-")]

    if evade:                        # 회피만 따로 보기
        _legend()
        return _evasion(detail=all_mode)
    if args:                         # 특정 시나리오 하나만 상세
        _legend()
        _detail(args[0], deep_red, rl_red, ai_red, ask_llm=True)
        return 0
    if ai_red:                       # 다채널 캠페인 공방 요약(참고용)
        return _adaptive_overview(deep_red, rl_red, ai_red)

    # 인자 없이 실행 → PART 1(15개 시나리오) + PART 2(5채널 회피)를 '한 번에 둘 다'
    detail = all_mode
    _legend()
    print(col("bold", "\n" + "#" * 72))
    print(col("bold", "#  공격은 두 종류 — 이 데모는 둘 다 보여줍니다:"))
    print(col("bold", "#   PART 1 · 회피 불가형 15개 시나리오  (hash변조·군집·복합·거버넌스·에이전트 등)"))
    print(col("bold", "#   PART 2 · 회피 가능형 5개 연속-값 채널 (GPS·CAN·C2·RF·센서 — 데이터 변조로 탐지 회피)"))
    print(col("bold", "#" * 72))
    print(col("bold", "\n===== PART 1/2 · 15개 시나리오 (전 공격 상황의 탐지·대응) ====="))
    if detail:
        _run_15_detail(deep_red, rl_red, ai_red)
    else:
        _overview()
    print(col("bold", "\n===== PART 2/2 · 회피 공방 (연속-값 채널의 데이터 변조 회피) ====="))
    _evasion(detail=detail)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
