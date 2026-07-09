# 베이스라인 대비 변경 요약 (기능 중심)

`Initial commit`(결정론 규칙 기반 mock) 대비 **현재 시스템이 무엇을 하게 되었는지**를 기능별로 정리한다.
(시간순·"언제 무엇을 고쳤다"가 아니라, 최종 기능과 그 근거 중심. 리뷰·병합 과정에서의 개선은 해당 기능 항목에 녹였다.)

## 0. 출발점 (baseline)

결정론 규칙 기반 UAV-UGV 임무보증 mock: 신뢰점수(PNT/C2/Route/Sensor/Mission) + 임계값 규칙 + 상태기계 +
allowlist + 해시체인 증거로그. **신경망·학습·LLM 없음.** 공격은 PNT drift / C2 지연·손실 / mission tamper
수준, Red 는 시나리오 타임라인을 **재생**만.

---

## 1. 탐지 — 규칙 + 실제 신경망 하이브리드

- **규칙/임계값 trust 점수** (baseline 확장): PNT·C2·Route·Sensor·Mission 에 더해 **CAN bus·RF/comms link·swarm**
  스코어러 추가. 명백한 공격을 결정론으로 즉시 탐지.
- **학습형 잔차 이상탐지 (CUSUM, F1)** [`scoring/anomaly_detector.py`]: 정상비행 GPS-INS 잔차 baseline 학습 →
  one-sided CUSUM 으로 **임계값 밑 은밀 드리프트** 탐지. fit-window 오염거부(물리-prior) 포함.
- **통합 신경망 오토인코더** [`ml/sim_detector.py`, `ml/autoencoder.py`]: torch 없이 numpy 로 순전파·역전파·Adam
  직접 구현한 **진짜 NN**. 전 관측상태 **23차원**(PNT·C2·센서·CAN·링크·mission·swarm)을 단일 모델로. **1회 학습→저장
  →로드-추론 전용**(정상 오탐 0, 전 공격축 탐지). 이상 시 **표준화 입력편차 |z| 로 채널 귀속** — 어느 채널 공격인지 태그.
- **공개 데이터셋 검증** [`ml/train_syncan.py`, `ml/train_can_frame.py`]: 같은 아키텍처를 실제 공개셋 2종에 비지도
  학습해 일반화 실증. **정직한 성능:** SynCAN plateau AUC **0.83** / flooding **0.76**(약점 병기), can-train-and-test
  DoS **0.998**.
- **자문 원칙:** ML(CUSUM·NN)은 `ml_anomaly` 채널로만 전달. 규칙이 모두 침묵할 때만 CAUTION 까지 올릴 수 있고
  (규칙-AND), **단독으로 UGV 를 멈추거나 액션을 실행하지 못함** → ML 오탐/적대적 회피가 제어에 개입 불가.

---

## 2. 공격 표면 — 7도메인 (참고자료 전부)

| 도메인 | 공격 | 탐지 채널 | 대응 |
|---|---|---|---|
| UAV 항법 | GPS 스푸핑/드리프트 + **은밀 sub-threshold** | PNT trust + CUSUM + NN | HOLD/복원 |
| UAV C2 | MAVLink 무서명 주입, 지연/손실/리플레이 | c2_resilience, link_security | reject/resync/주파수홉 |
| **UGV 내부버스** | CAN 고빈도 주입 + 리플레이(SecOC) + **은밀 rate drift** | bus_integrity(CAN IDS) + NN | CAN 세그먼트 격리 |
| UGV 센서 | 타임스탬프 스큐 / 신뢰도 저하 | sensor_consistency | HOLD |
| 소형 UAV RF | WiFi/BT deauth·rogue AP | link_security | 주파수홉/재연결 |
| 광역 관제 | RF 재밍(SNR), LTE/5G 셀 스푸핑 | link_security | 주파수홉 |
| **군집(swarm)** | 위장노드 BFT 초과 합의공격 | swarm_integrity(BFT n≥3f+1) | 위장 노드 격리 |

극한(다벡터 동시)·복구불가(백업 소진)·에이전트-보안 시나리오 포함 **15종**. mission 아닌 F4 fixture 는 자체 러너.

---

## 3. 적대자(Red) — 학습형 AI

- **스크립트 재생**(baseline) 외에 **학습형/적응형 적대자**를 추가. blue 상태를 관측해 공격을 스스로 선택.
- **강화학습** [`ml/rl_red.py`(tabular Q-learning), `ml/rl_red_deep.py`+`ml/qnet.py`(심층 DQN, 경험재생+타깃망)]:
  환경=blue 신뢰점수, 행동=(채널,강도), 보상=임무피해−규칙탐지 페널티. **1회 학습→저장→추론 전용**.
- **휴리스틱 적응형** [`agents/adaptive_red_agent.py`]: 탐지되면 채널 전환, 안 되면 에스컬레이션(학습 아님, 대조용).
- **회피형 적응** [`agents/evasive_red_agent.py`]: 공격 채널은 **고정**하고 blue 탐지 결과를 보고 **데이터 값을 다르게
  변조**(탐지→은밀화, 미탐→강화)해 '탐지 문턱 바로 밑'을 탐색. GPS·CAN은 은밀 구간 존재(회피 성공), C2·RF·센서는
  정상값이 안정적이라 견고 탐지(회피 불가) — **채널별 회피 난이도를 억지 없이 병기**.
- **정직한 실측**(이론천장 4000 대비): 심층 DQN **3975** > tabular **3748** > 랜덤 3256. 학습이 랜덤·무지성보다 우수함을
  실증하되, 환경이 작아 **~600 에피소드에서 천장 수렴**(더 학습해도 안 오름)도 명시.

---

## 4. 방어·거버넌스 — 결정론 제어 (안전 실행은 규칙에 고정)

- **상태기계 severity ladder** [`policy/state_machine.yaml`]: NORMAL→CAUTION→CONSTRAINED→DEGRADED, 그리고
  **감시 RECOVERY** 경유 재개. **held UGV 는 절대 NORMAL 로 직행하지 못하고**, 안정(15s 건강) 조건이 충족될 때만
  RECOVERY 를 통해 재개 → 위협 해소 후 UGV 가 **stranded 되지 않음**. RECOVERY 중에도 **2차 CAN/RF/swarm 공격은
  타깃 대응**(격리/주파수홉/격리)을 받음.
- **고위험 승인 게이트 (F3)** [`agents/defense_agent.py`]: `safe_return`·`mission_abort` 같은 고위험·비가역 조치는
  운용자 승인(`PENDING_HUMAN_APPROVAL`)으로 보류하고 가역 HOLD 로 make-safe. **논블로킹**(사람 없어도 안전정지) —
  DoD *Governable* 원칙. 데모는 **승인 후처리 라이프사이클**(보류 → 운용자 승인 시 조치 실행 / 거부 시 안전정지 유지)까지 시연.
- **회복탄력성(원래 임무 복귀):** 공격 무력화 후 RECOVERY→NORMAL 복귀 + `resume_ugv`로 임무 재개·완주. 지표
  `recovery_success`·`recovery_time_s`·`ugv_resumed`·`mission_completed`로 측정, 데모 종료에 **회복탄력성 결과** 명시.
- **AI 에이전트 자기방어 (F4)** [`agents/agent_trust_guard.py`]: prompt injection / tool 남용 / memory poisoning 을
  allowlist·provenance·위험인자 스크린으로 차단(실제 툴 미실행). **메인 파이프라인에 통합** — 시나리오가 선언한
  `agent_security` 이벤트를 사전점검해 공유 증거체인에 기록.

---

## 5. 추론·설명 — LLM 자문

- **LLM 분석 에이전트** [`agents/llm_analysis_agent.py`, `tools/llm_demo.py`]: 실제 **Claude(opus-4-8)**가 탐지 증거를
  추론해 캠페인 요약·**MITRE ATT&CK/ATLAS 매핑**·대응 권고 생성. **자문 전용(실행권 0)**, F4 가드가 입력 스크린,
  키 없으면 결정론 fallback(정직 표시). 안전 파이프라인(`run_demo`)의 인시던트 리포트는 LLM 무관(결정론 설명기).

---

## 6. 증거·감사·지표 (정직성)

- **해시체인 증거로그 + 매니페스트**: append-only per-record 해시체인에 더해 **count/final-hash 매니페스트** 교차검증으로
  **tail 절단·전체 재작성**까지 탐지(한계: 매니페스트는 out-of-band 보호 필요).
- **정직한 지표:** ML 탐지는 **채널 귀속**으로 올바른 공격에만 크레딧(다른 공격 경보로 위조 불가), `autonomous_action_rate`
  는 **게이트된 고위험 조치를 반영**해 <1.0 로 정직 보고, `nn_inference_only` 는 디스크 로드 시에만 True, AUC 는 동점을
  중간순위로 처리. 안전 불변식: `high_risk_auto_executed_without_approval == 0`, `human_intervention_count == 0`.

---

## 7. 실행·데모

- **대표: `demo.py --all`** — 한 번에 둘 다: **PART 1**(회피 불가형 15개 시나리오 tick별 상세: 탐지→대응→회복→F3
  후처리) + **PART 2**(회피 가능형 5채널: red가 데이터 변조로 탐지 회피). `demo.py`(요약)·`--evade`(회피만)·
  `scenarios/<이름>.json`(한 시나리오)·`--deep-red|--ai-red`(참고 red 모드).
- **쉬운 말 출력:** 맨 위 **용어 안내**(이상점수·규칙·추세감시·정탐/오탐/미탐) + 한글 필드/한글 리포트 →
  물어볼 필요 없이 읽힘. 각 tick에 판정(✓정탐/✓정상/⚠오탐/✗미탐)을 정답(`tick.labels`) 대조로 표기.
- **`run_demo.py`**: 시나리오 실행 → `results/`(타임라인·액션·증거로그·지표·인시던트 리포트·대시보드).
  `tools/llm_demo.py`(LLM 분석)·`tools/build_dashboard.py`(자체완결 HTML 대시보드).

---

## 8. 문서·테스트·의존성

- **문서:** 본 요약(`CHANGES.md`) + `TRACEABILITY.md`(위협→방어→AI→증거 매트릭스)·`STANDARDS.md`(결정론 제어·ML 자문·
  human-on-the-loop 근거; DO-178C/NIST/DoD)·`SPEC.md`(데이터모델/스코어링/정책/증거/NN/RL/게이트)·README.
- **테스트:** 128개(전부 통과) — 스코어링·정책·F3 게이트·증거체인 변조탐지·CUSUM·NN(공개셋 포함)·RL 실측(정책 로드→
  롤아웃)·adaptive/deep RL·evidence 매니페스트·전 시나리오 불변식.
- **의존성:** numpy(ml), anthropic(llm) 선택 의존. 대용량 공개 데이터셋(`ml/data/`)은 gitignore, 학습된 모델(JSON)만 커밋.

---

## 9. 참고 (저장소 상태)

위 전부는 `Initial commit` 하나 위의 **미커밋(untracked/modified)** 상태. 규모: 신규 `ml/`(10 모듈+5 모델)·RL/LLM/adaptive
에이전트·서사 데모·S1~S3 스코어러·다수 시나리오·문서, 기존 다수 파일 확장. 논리적 단위 커밋 정리는 별도.
