# AI Agent 기반 UAV-UGV 경로정찰 임무보증 Mock Simulator

> 📦 **GitHub**: https://github.com/Lee-Seungwon1215/DAH_LIGpt   ·   🎬 **데모영상**: https://youtu.be/k0Bwk0djzWA   ·   팀 LIGpt

UAV가 UGV의 이동 예정 경로를 먼저 정찰하는 동안 **Red Agent**가 PNT drift / C2 latency·loss /
waypoint(mission hash) mismatch / CAN·RF·swarm / **stealth sub-threshold 위협**을 주입하고,
**Blue Agent**(Observer → **규칙 + 실제 신경망 이상탐지** → Policy Engine → Defense → **Governance Gate**)가
탐지·제한·복구·재개를 자동 수행하는 **계층형(하이브리드) Mock Simulator** 입니다.

> **AI-vs-AI.** Red는 스크립트 재생뿐 아니라 **강화학습으로 학습한 적대자**(tabular Q-learning / 심층 DQN)로도
> 구동됩니다 — blue 상태를 관측해 공격을 스스로 고릅니다. Blue의 탐지는 **실제 신경망(오토인코더)** + 규칙 +
> **실제 LLM(Claude) 자문**입니다. 즉 **양쪽에 학습형 AI**가 있고, 안전 **실행**만 결정론으로 둡니다.
> 서사형 데모 `demo.py`로 red↔blue 공방을 tick 단위로 볼 수 있습니다(아래 [실행](#실행)).

> **핵심 원칙 — 가역성 기반 권한 분리(governable autonomy).**
> 저위험·가역 조치(로그수집·HOLD·복원 등)는 **런타임 사람 개입 없이 결정론 정책으로 자동 실행**됩니다.
> 고위험·비가역 조치(`safe_return`·`mission_abort`)는 **운용자 승인(human-on-the-loop)** 으로 게이트되며,
> 승인 대기 중에는 가역적 HOLD로 자동 make-safe 합니다. 이는 *논블로킹*이라 머신스피드 대응과 감독을 동시에
> 보존합니다(DoD *Governable* 원칙; 근거 [docs/STANDARDS.md](docs/STANDARDS.md) §5).
>
> 신뢰점수·정책·안전조치 **실행은 검증된 결정론 코드**로 두고, **ML은 자문(탐지)에만** 씁니다 — 근거는
> 인증(DO-178C)·적대적 ML·GPS 스푸핑 탐지 SOTA 문헌([docs/STANDARDS.md](docs/STANDARDS.md) §2–4).
> 실제 RF 재밍·GPS/GNSS 신호 송출·외부 네트워크 공격·실물 기체 제어는 **구현하지 않습니다.** 모든 공격은
> Mock Simulator 내부 JSON 상태 필드 변경으로만 모사합니다([docs/SAFETY.md](docs/SAFETY.md)).

## 데모 미리보기 (터미널 녹화)

아래는 `demo.py` 실행 화면을 그대로 녹화한 것입니다. 직접 재현하려면 [빠른 시작](#빠른-시작-데모) 참조.

**① 복합 공격 — 탐지 → 대응 → 복구** (`demo.py scenarios/combined_attack.json`)
정상 순항 중 GPS 스푸핑이 주입되면 신경망 이상점수가 급등(0.04→66.79)하며 `NORMAL→CAUTION` 전이, 자동 대응이 이어집니다.

![복합 공격 공방 데모](docs/demo_combined_attack.gif)

**② 회피형 AI 공방 (AI-vs-AI)** (`demo.py --evade scenarios/combined_attack.json`)
학습형 Red가 blue 탐지를 보고 값을 문턱 밑으로 변조해 회피 — GPS·CAN에선 회피 성공, 안정 채널(C2·RF·센서)에선 즉시 탐지. 방어의 가치는 '무적'이 아니라 **공격 비용↑ + 회복력**임을 정직하게 보여줍니다.

![회피형 AI 공방](docs/demo_evasion_aivsai.gif)

**③ 거버넌스 게이트 (F3, governable autonomy)** (`demo.py scenarios/critical_no_recovery.json`)
복구 불가 위험에서 고위험 `safe_return`을 자동 실행하지 않고 **운용자 승인 대기(PENDING)** 로 보류, 그사이 `hold_ugv`로 make-safe 합니다.

![거버넌스 게이트 F3](docs/demo_governance_gate_f3.gif)

> 에이전트 역할·협력 구조·기술스택 다이어그램: [docs/architecture.html](docs/architecture.html) (브라우저로 열기).

## 빠른 시작 (데모)

```bash
# 1) 설치 (numpy 포함 — NN 탐지·RL 적대자에 필요)
python3 -m venv .venv                                  # 가상환경 이름을 '.venv' 로 만들면 아래 명령이 그대로 동작
./.venv/bin/python -m pip install -e ".[dev]"          # LLM 리포트까지 원하면 ".[dev,llm]"
#  ※ 가상환경 이름이 다르거나 활성화(activate)해서 쓰면, 아래 모든 './.venv/bin/python' 을 그냥 'python' 으로 바꿔 실행.
#     활성화 예:  source <내환경이름>/bin/activate   (Windows:  <내환경이름>\Scripts\activate)  →  이후  python demo.py --all

# 2) ★★★ 대표 데모 — 이거 하나면 전부 (tick별 상세):
#    PART 1 · 회피 불가형 15개 시나리오 (hash변조·군집·복합·거버넌스·에이전트 등)의 탐지·대응·F3 후처리
#    PART 2 · 회피 가능형 5개 연속-값 채널 (GPS·CAN·C2·RF·센서) — red가 데이터를 변조해 탐지 회피
./.venv/bin/python demo.py --all            # ★대표: PART 1 + PART 2 tick별 상세 전부 (~4000줄)
./.venv/bin/python demo.py                  # (짧게) 같은 내용 요약본

# 3) (초점) 회피 공방만 따로 보고 싶을 때
./.venv/bin/python demo.py --evade --all    # 회피 tick별 상세만 (예: CAN 212Hz→162Hz 로 낮춰 회피)
./.venv/bin/python demo.py --evade          # 회피 요약만

# 4) (선택) 전체 테스트
./.venv/bin/python -m pytest
```

**대표 시연은 `demo.py --all` 하나면 됩니다** — 15개 시나리오(탐지·대응·보류 조치 F3 후처리) + 5채널 회피
공방까지 tick 단위로 전부 나옵니다. 짧게 훑으려면 `demo.py`(요약본).

> **공격은 두 종류로 나뉩니다** — ① **회피 불가형**: hash 변조·백업소진·군집 BFT·에이전트 공격 등은 값이
> 연속적이지 않아 "조금 낮춰 숨기기"가 불가능(전부 아니면 전무) → PART 1의 15개 시나리오. ② **회피 가능형**:
> GPS·CAN·C2·RF·센서처럼 연속 값을 가진 채널은 red가 문턱 밑으로 변조해 회피 시도 가능 → PART 2. 이 둘을
> 합쳐야 전 공격을 다룹니다(그래서 `demo.py`가 둘 다 실행).

**기타 red 모드 (참고):**

```bash
./.venv/bin/python demo.py --ai-red   scenarios/combined_attack.json   # 다채널 캠페인(탐지되면 다른 채널로 전환)
./.venv/bin/python demo.py --deep-red scenarios/combined_attack.json   # 학습된 심층 RL(CAN 집중, 학습 근거는 ml/rl_red*.py·테스트)
./.venv/bin/python run_demo.py --scenario scenarios/combined_attack.json  # 지표·증거로그·리포트·대시보드 산출
```

- 학습된 모델(`ml/models/*.json`)은 **저장소에 동봉**돼 있어 **다운로드/재학습 없이 바로 추론**됩니다.
- 미션은 **키 없이 로컬 AI**(NN 탐지 + red)로 돌고, **맨 끝 리포트 단계에서만** `ANTHROPIC_API_KEY`를 물어봅니다
  (넣으면 실제 Claude, 엔터면 결정론 fallback). 미리 `export` 해두면 자동 사용.
- 시스템이 무엇을 하는지 사람 눈높이 설명: **[final_docs/](final_docs/)** (시나리오·데이터·모델·기능 정리).

## 요구사항 · 의존성 · 환경변수

### 실행 요구사항
- **Python ≥ 3.11** (개발·검증 환경: 3.14). OS 무관(macOS / Linux / Windows).
- 외부 서비스·GPU·네트워크 **불필요**. 미션 전체가 로컬에서 결정론적으로 돌고, 학습된 모델
  가중치(`ml/models/*.json`)가 저장소에 동봉돼 **재학습·다운로드 없이 바로 추론**됩니다.
- LLM 리포트(선택)만 인터넷 + `ANTHROPIC_API_KEY`가 필요합니다. 없어도 결정론 fallback으로 완주합니다.

### 의존성 (`pyproject.toml`)
| 그룹 | 패키지 | 용도 | 설치 |
|---|---|---|---|
| **필수(base)** | `numpy>=1.24` | 실제 NN 탐지기(오토인코더)·RL 적대자 — **torch 없이 numpy로 직접 구현** | `pip install -e .` |
| 필수(base) | `pyyaml>=6.0` | 시나리오/설정 로딩 | (base에 포함) |
| **dev** | `pytest>=7.0` | 테스트 스위트 | `pip install -e ".[dev]"` |
| **llm**(선택) | `anthropic>=0.40` | 실제 Claude 분석 에이전트(자문 전용). 없으면 결정론 fallback | `pip install -e ".[dev,llm]"` |

> `ml` extra는 back-compat용이며 numpy는 이미 base 의존성입니다. 표준 라이브러리 외 런타임 의존성은
> 위가 전부입니다(경량).

### 설치
```bash
python3 -m venv .venv                           # 가상환경(이름 '.venv' 권장)
./.venv/bin/python -m pip install -e ".[dev]"   # 필수 + 테스트
# LLM 리포트까지: ./.venv/bin/python -m pip install -e ".[dev,llm]"
```
> 가상환경을 `activate`했거나 이름이 다르면, 문서의 `./.venv/bin/python` 을 그냥 `python` 으로 바꿔 실행하세요.

### 환경변수
| 변수 | 필수 | 기본값/미설정 시 | 설명 |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | 선택 | **미설정이면 결정론 fallback** 리포트 | 실제 Claude(opus-4-8) 분석 에이전트 인증 키. **미션 실행에는 불필요** — 맨 끝 리포트 단계에서만 사용. 미리 `export`하면 자동 사용, 안 했으면 `demo.py`/`tools.llm_demo`가 실행 끝에 1회 입력을 물어봄(엔터 시 건너뜀). |

```bash
export ANTHROPIC_API_KEY=sk-ant-...   # (선택) 넣으면 실제 Claude 리포트, 안 넣으면 결정론 fallback
```
> 그 외 시드/하이퍼파라미터(`SEED` 등)는 **환경변수가 아니라 코드 상수**입니다(재현성 보장). 키는 로그·산출물에
> 저장되지 않습니다.

## 아키텍처

```
Scenario JSON ─▶ MissionSimulator ──(MissionTick)──▶ RedAgent(attack inject)
                                                          │
                                                          ▼
                                    ObserverAgent(rule scoring) ─┬─▶ ResidualAnomalyDetector
                                                                 │      (F1 learned CUSUM, advisory)
                                                                 ▼
        JudgeAgent ◀── EvidenceLogger ◀── DefenseAgent ◀────── PolicyEngine (rule + ml-AND)
        (metrics,      (jsonl, hash    (F3 gate: high-risk       │
         report)        chain)          → operator approval)      └─▶ AgentTrustGuard (F4 self-defense)
```
- **1차 탐지(규칙):** PNT/C2/Route/Sensor/Mission trust 점수(임계값). 명백한 공격을 빠르게.
- **2차 탐지(ML, F1):** GPS-INS 잔차 CUSUM — 규칙이 놓치는 **임계값 밑 은밀 드리프트**를 잡음. **자문 전용**(규칙과 AND, 단독 실행 불가).
- **왜 두 겹인가 — 공격 프로파일이 다르기 때문:** ① *크기-비례형*(CAN 폭주·RF 재밍·C2 지연)은 커야 위력·작으면 무의미 →
  **한 순간 값 검사(임계값)**로 충분. ② *누적/정밀-민감형*(GPS 스푸핑·센서)은 작아도 지속되면 위험 → **추세 검사(CUSUM)**가
  담당. GPS는 raw 위치가 아니라 **GPS-INS(독립 센서) 잔차**를 보므로, **차량이 이동해도** 두 센서가 같이 움직여 잔차 ~0 →
  **오탐 없음**, 스푸핑만 잔차를 벌린다.
- **실행(가드레일):** 결정론 Policy Engine + allowlist. **F3:** 고위험·비가역 조치는 운용자 승인 게이트.
- **자기방어(F4):** AgentTrustGuard가 prompt injection / tool 남용 / memory poisoning을 차단(MITRE ATLAS).

### 공격 표면 커버리지 (참고자료 7시나리오 기준)

| # | 도메인 | 공격 | 탐지 채널(scoring) | 대응 | 시나리오 |
|---|---|---|---|---|---|
| 1 | UAV 항법 | GPS 스푸핑/드리프트 + **은밀 sub-threshold** | PNT trust + **ML CUSUM(F1)** | HOLD/복원 | `combined`, `stealth_pnt_drift` |
| 2 | UAV C2 | **MAVLink 무서명 주입**, C2 지연/손실/리플레이 | link_security, c2_resilience | reject/resync/주파수홉 | `link_attack`, `combined` |
| 3 | **UGV 내부버스** | **CAN 고빈도 주입 + 리플레이(SecOC)** | **bus_integrity(CAN IDS)** | CAN 세그먼트 격리 | `ugv_can_attack` |
| 4 | UGV 센서 | 센서 스큐/신뢰도 저하 | sensor_consistency | HOLD | `combined` |
| 5 | 소형 UAV RF | **WiFi/BT deauth·rogue AP 탈취** | **link_security** | 주파수홉/재연결 | `link_attack` |
| 6 | 광역 관제 | **RF 재밍(SNR), LTE/5G 셀 스푸핑** | **link_security** | 주파수홉 | `link_attack` |
| 7 | **군집(swarm)** | **위장노드 BFT 초과 합의공격** | **swarm_integrity(BFT)** | 위장 노드 격리 | `swarm_attack` |

굵은 항목이 이번 확장(S1~S3)으로 추가된 커버리지입니다. 참고자료의 7개 도메인 시나리오를 모두 모델링합니다.

- **Trust 점수 (결정론적 코드로만 계산):** PNT Trust · C2 Resilience · Route Integrity · Sensor Consistency · Mission Risk
- **상태기계:** `NORMAL → CAUTION → CONSTRAINED → DEGRADED → RECOVERY → AUTO_GOVERNED_RECOVERY`
- **방어 action (allowlist + threshold 로 AUTO_POLICY 자동 승인):** collect_more_logs / discard_stale_messages /
  hold_ugv / reject_mission_update / restore_verified_plan / state_resync / switch_degraded_mode /
  safe_return / mission_abort / resume_ugv

## AI Agent 가 적용된 지점

이 프로젝트에서 "AI"는 **자율 멀티에이전트(agentic autonomy)** + **학습형 이상탐지(ML)** + **AI 에이전트 보안**에
있습니다. 핵심 설계는 **역할 분리**입니다 — **탐지**는 규칙+ML 하이브리드, **추론·권고**는 자문 전용,
**안전조치 실행**은 검증된 결정론 정책. LLM 은 제어 루프에 들어가지 않습니다(근거 [docs/STANDARDS.md](docs/STANDARDS.md)).

| # | AI 적용 영역 | 무엇을 / 어디에 | 왜 이렇게 설계했나 |
|---|---|---|---|
| 1 | **멀티 에이전트 자율 파이프라인** | RedAgent·ObserverAgent·DefenseAgent·JudgeAgent 가 `perceive → decide → act` 루프로 협업 — [agents/](agents/) | 공격/지각/판단/평가를 독립 에이전트로 분리한 agentic 구조 |
| 1b | **학습형 AI 적대자 (Red, RL)** | blue 상태를 관측해 공격 채널·강도를 스스로 고르는 정책을 **강화학습**(tabular Q-learning, 심층 DQN)으로 학습 → 저장 → **추론 전용** — [ml/rl_red.py](ml/rl_red.py), [ml/rl_red_deep.py](ml/rl_red_deep.py), 휴리스틱 적응형 [agents/adaptive_red_agent.py](agents/adaptive_red_agent.py) | 참고자료의 "AI 에이전트끼리 공방"을 스크립트가 아닌 **실제 학습형 적대자**로 구현 |
| 2 | **하이브리드 탐지 (규칙 + 학습형 ML, F1)** | 정상비행에서 학습한 GPS-INS 잔차 CUSUM 이 **임계값 밑 은밀 드리프트**를 탐지 — [scoring/anomaly_detector.py](scoring/anomaly_detector.py). **자문 전용**(규칙과 AND, 단독 실행 불가) | 규칙이 구조적으로 못 잡는 sub-threshold 위협을 잡되, 적대적 ML·인증 리스크를 피하려 결정론 CUSUM 선택(물리기반 SOTA) |
| 3 | **자율 의사결정 + 거버넌스 게이트 (Policy Engine, F3)** | threshold 기반 상태전이 + allowlist + fallback 자동선택. **고위험·비가역 조치는 운용자 승인 게이트**(논블로킹, HOLD로 make-safe) — [agents/defense_agent.py](agents/defense_agent.py), [policy/](policy/) | 가역 조치는 머신스피드 자동, 비가역 조치는 human-on-the-loop — DoD *Governable* 원칙 |
| 4 | **AI 에이전트 보안 (Agent Trust Guard, F4 배선됨)** | prompt injection / tool 남용 / memory poisoning 을 탐지·차단·격리, **메인 루프에 연결** — [agents/agent_trust_guard.py](agents/agent_trust_guard.py) | MITRE ATLAS / CISA Agentic-AI 위협에 대한 에이전트 자기방어 |
| 5 | **실제 LLM 분석 에이전트 (자문 전용)** | Claude(opus-4-8)가 증거를 추론해 캠페인 요약·MITRE 매핑·권고 생성 — [agents/llm_analysis_agent.py](agents/llm_analysis_agent.py). 키 없으면 결정론 fallback. `run_demo`의 인시던트 리포트는 결정론 [agents/explanation_agent.py](agents/explanation_agent.py) 사용 | LLM 은 서술만, action 승인 불가 → 환각이 제어에 개입 불가 |

### 설계 원칙 — 왜 점수·정책은 결정론적인가

PNT Trust·C2 Resilience·Route Integrity·Sensor Consistency·Mission Risk 와 상태 전이는
[scoring/](scoring/) 의 **결정론적 함수**로 계산합니다. LLM 이 기체 제어를 판단하지 않는 것은 한계가 아니라
**방산 무인체계 신뢰성 관점의 강점**입니다 — ① 동일 seed 로 완전 재현 가능, ② 모든 판단이
`evidence_log.jsonl` 에 hash-chain 으로 감사 가능, ③ LLM 환각/비결정성이 안전 판단에 개입하지 못함.
즉 **"판단·실행은 검증된 결정론적 정책, 서술은 LLM"** 으로 역할을 분리한 것이 이 시스템의 AI 설계 핵심입니다.

## 실제 AI 구성요소 — 신경망(NN) + LLM

결정론 안전제어는 유지하되, **탐지·추론 계층엔 실제 학습형 AI**를 씁니다.

- **진짜 신경망 (오토인코더, [ml/autoencoder.py](ml/autoencoder.py)):** torch 없이 numpy로 **순전파·역전파·Adam·MSE 재구성손실을 직접 구현** — wrapper/하드코딩 아님. **모델 3개, 역할 분리:**
  - **① 라이브 통합 탐지기 ([ml/sim_detector.py](ml/sim_detector.py)):** **전 관측상태(23차원: PNT·C2·센서·CAN·링크·mission·swarm)를 아우르는 단일 실제 NN.** 1회 학습→저장→**로드-추론 전용**(`nn_inference_only=True`, 데모 시 재학습 없음). 정상 **오탐 0**, **모든 공격축 탐지**(CAN·RF·swarm·mission·PNT), 규칙이 놓친 sub-threshold까지 포착. 자문 전용(규칙-AND). 학습: `python -m ml.train_sim`.
  - **②③ 공개 데이터셋 검증(방법 증명):** 같은 오토인코더 아키텍처를 **실제 공개셋 2종**에 비지도 학습 — **SynCAN**(IEEE Access 2020, 신호레벨) + **can-train-and-test**(Comp&Sec 2024, 프레임레벨). 다른 feature 공간으로 일반화됨을 실증(`python -m ml.train_syncan` / `ml.train_can_frame`).
    - **정직한 성능(체리픽 없이):** SynCAN plateau **AUC 0.83**(recall 0.46) / **flooding AUC 0.76·recall 0.04**(같은 모델이 flooding엔 약함 — 정직하게 병기), 정상 오탐 0.55%. can-train-and-test DoS **AUC 0.998·recall 0.998**. 비지도 단일모델의 한계를 있는 그대로 보고합니다.
- **LLM 분석 에이전트 ([agents/llm_analysis_agent.py](agents/llm_analysis_agent.py)):** 실제 **Claude(opus-4-8, adaptive thinking, 구조화 JSON)**가 탐지 증거를 추론해 캠페인 요약·**MITRE ATT&CK/ATLAS 매핑**·대응 권고 생성. **자문 전용**(실행권 0) — 환각/인젝션이 제어에 개입 불가. **F4 가드**가 입력의 프롬프트 인젝션을 차단. **미션 전체는 키 없이 로컬 AI로 실행**되고, **맨 끝 리포트 단계에서만 키를 물어봄** — 넣으면 실제 Claude, 엔터/무키면 결정론 fallback(안전망; LLM 대용 아님).
  - **어디서 실행되나(정직):** 이 LLM 분석 에이전트는 **`demo.py` / `tools/llm_demo.py`**에서 구동됩니다. **`run_demo.py`의 `incident_report.md`는 결정론 설명 에이전트([agents/explanation_agent.py](agents/explanation_agent.py))**를 쓰며 LLM을 호출하지 않습니다(안전 파이프라인은 LLM 무관). LLM 추론을 눈으로 보려면 `./.venv/bin/python -m tools.llm_demo <scenario>`.
- **학습형 RL 적대자 (Red):** 시뮬레이터를 학습 환경으로 삼아, blue의 신뢰점수 상태를 관측해 `(공격채널, 강도)`를 고르는 정책을 **강화학습**으로 학습(보상 = 임무피해 − 규칙탐지 페널티). **1회 학습→저장→추론 전용**(데모는 저장된 가중치만 로드).
  - **tabular Q-learning** ([ml/rl_red.py](ml/rl_red.py), 32상태×15행동) · **심층 DQN** ([ml/rl_red_deep.py](ml/rl_red_deep.py), numpy Q-네트워크, 연속 7차원 상태, 경험재생+타깃망).
  - **정직한 성능(실측, 이론천장 4000 대비):** 심층 DQN **3975(99%) > tabular ~3748(94%) > 랜덤 3256(81%) > 무지성 전채널공격 3800(95%)**. 학습이 랜덤·무지성보다 우수함을 실증. **한계도 명시:** 환경이 작아(채널 5·강도 3) 정책이 **~600 에피소드에서 천장 수렴** — 더 학습해도 안 오름. 소형이지만 진짜 학습된 적대자입니다. 학습: `python -m ml.rl_red` / `ml.rl_red_deep`.
  - **휴리스틱 적응형**([agents/adaptive_red_agent.py](agents/adaptive_red_agent.py))도 별도 제공(학습 아님; 탐지되면 채널 전환, 안 되면 에스컬레이션 — 비교·대조용).

> **왜 순수 딥러닝을 제어에 안 쓰나:** 안전 제어는 결정론이 인증(DO-178C)·감사·재현에 유리(→[docs/STANDARDS.md](docs/STANDARDS.md)). NN/LLM은 **탐지·추론 자문**에만. AIxCC 2024-25 우승 시스템들도 LLM을 퍼징·정적분석과 결합한 **하이브리드**로 씀.

## 실행

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -e ".[dev]"

# 전체 테스트
./.venv/bin/python -m pytest

# 복합 공격 데모 (자동 탐지 → HOLD → reject → restore → resync → resume)
./.venv/bin/python run_demo.py --scenario scenarios/combined_attack.json

# 정상 임무 데모 (불필요한 HOLD/RECOVERY 없이 완주, ML 오탐 0)
./.venv/bin/python run_demo.py --scenario scenarios/normal.json

# [F1] 은밀 위협 데모 — 규칙은 침묵(pnt_trust=100), ML CUSUM이 sub-threshold 드리프트 탐지
./.venv/bin/python run_demo.py --scenario scenarios/stealth_pnt_drift.json

# [F3] 고위험 게이트 데모 — 복구 불가 위험에서 safe_return이 운용자 승인 대기(PENDING)로 보류
./.venv/bin/python run_demo.py --scenario scenarios/critical_no_recovery.json

# [S1] UGV CAN 내부버스 공격 — 고빈도 주입(IAT→5ms)+리플레이(SecOC 실패) → CAN IDS 탐지·격리
./.venv/bin/python run_demo.py --scenario scenarios/ugv_can_attack.json

# [S2/S3] RF+통신링크 공격 — 재밍(SNR붕괴)+WiFi deauth+LTE 셀스푸핑+MAVLink 무서명주입 → 주파수홉
./.venv/bin/python run_demo.py --scenario scenarios/link_attack.json

# [S3] 군집 합의 공격 — 위장노드가 BFT 허용치 초과 → BFT 무결성 탐지·노드 격리
./.venv/bin/python run_demo.py --scenario scenarios/swarm_attack.json

# [변조 복구불가] 백업 소진 tamper → mission_abort 승인 게이트(무한루프 방지)
./.venv/bin/python run_demo.py --scenario scenarios/unrecoverable_tamper.json

# 결과 시각화 대시보드 생성 (self-contained HTML, 브라우저로 열기)
./.venv/bin/python tools/build_dashboard.py    # -> results/dashboard.html
```

### 서사형 데모 — tick 단위 공방 (색상 로그, 위 [빠른 시작](#빠른-시작-데모) 참조)

```bash
./.venv/bin/python demo.py --all                                       # ★대표: 15개 시나리오 + 5채널 회피 전부 상세
./.venv/bin/python demo.py --evade --all                               # 회피 공방만 tick별 상세
./.venv/bin/python demo.py scenarios/combined_attack.json              # 한 시나리오만 상세(스크립트 red)
./.venv/bin/python demo.py --deep-red scenarios/combined_attack.json   # 참고: 학습된 심층 RL(CAN 집중)
./.venv/bin/python -m tools.llm_demo scenarios/combined_attack.json    # LLM 분석만 따로
```
- 출력 맨 위 **용어 안내** + 한글 필드/리포트. 각 tick: `[공격]→[입력]→[규칙]·[신경망]→[정책]·[대응]`, 판정(✓정탐/✓정상/⚠오탐/✗미탐).
- 미션은 **키 없이 로컬 AI**로 실행, 맨 끝 리포트 단계에서만 `ANTHROPIC_API_KEY`를 물어봄(넣으면 실제 Claude, 엔터면 결정론 fallback).

### 학습 (오프라인 1회 — 데모는 저장된 가중치만 로드)

```bash
./.venv/bin/python -m ml.train_sim        # 통합 탐지 NN (blue)  -> ml/models/sim_ae.json
./.venv/bin/python -m ml.rl_red           # tabular RL 적대자   -> ml/models/red_q.json
./.venv/bin/python -m ml.rl_red_deep      # 심층 DQN 적대자     -> ml/models/red_dqn.json
./.venv/bin/python -m ml.train_syncan     # 공개셋 검증(SynCAN)  (데이터 필요)
./.venv/bin/python -m ml.train_can_frame  # 공개셋 검증(can-train-and-test)
```

## 산출물 (`results/`)

| 파일 | 내용 |
|---|---|
| `mission_timeline.jsonl` | tick 별 시뮬레이터 상태 로그 |
| `agent_actions.jsonl`    | Defense/Policy action 로그 |
| `evidence_log.jsonl`     | append-only, hash-chained 증거 로그 (+`.manifest.json`: tail절단·재작성 탐지용 count/final-hash) |
| `metrics.json`           | 자율성/탐지/복구 지표 (`human_intervention_count == 0`) |
| `incident_report.md`     | 자동 생성 인시던트 리포트 |
| `dashboard.html`         | 자체완결 시각화 콘솔 (점수 타임라인·상태기계·이벤트 로그, combined/normal 토글) |

## 문서

- **[final_docs/](final_docs/)** — **사람 눈높이 정리본**: 시나리오(공격자·방어자가 뭘 하나)·사용 데이터·사용 모델·기능 정리
- [docs/TRACEABILITY.md](docs/TRACEABILITY.md) — **위협→방어→AI에이전트→증거 추적성 매트릭스** (ATT&CK/ATLAS/D3FEND/EMB3D/SPARTA 매핑)
- [docs/STANDARDS.md](docs/STANDARDS.md) — **표준 매핑 + 설계 근거** (왜 결정론 제어·ML 자문·human-on-the-loop 인가; DO-178C/NIST/DoD 인용)
- [docs/SPEC.md](docs/SPEC.md) — 데이터 모델 / scoring / policy / evidence / **ML detector / F3 gate** 스펙
- [docs/SAFETY.md](docs/SAFETY.md) — 안전 범위와 구현 제외 항목
- [docs/architecture.html](docs/architecture.html) — 에이전트 역할·협력 구조·기술스택 다이어그램 (브라우저로 열기)
