# SPEC — 데이터 모델 / Scoring / Policy / Evidence

이 문서는 시스템의 데이터 모델 · scoring · policy · evidence 스펙을 구현 관점에서 요약한 참조 문서입니다.

## 1. 데이터 모델 (`simulator/models.py`)

- `Position(x, y, z=0.0)`
- `UAVState(true_pos, gps_pos, ins_pos, imu_delta, velocity_mps, accel_mps2, waypoint_id, gps_time_offset_ms=0.0)`
  - `true_pos` 는 **simulator ground truth** 이며 Observer/Defense 가 직접 신뢰 판단에 사용하지 않는다.
  - `gps_pos` 는 공격자가 흔들 수 있는 외부 PNT 값, `ins_pos` 는 IMU/INS 추정값.
- `C2State(seq, latency_ms, packet_loss_window, heartbeat_gap_s, stale_ratio, sequence_gap_count=0)`
- `MissionPlanState(approved_hash, current_hash, version, command_source, geofence_violation_predicted, waypoint_sequence_valid=True, last_verified_plan_available=True)`
  - `command_source ∈ {GCS_AUTH, GCS_UNAUTH, UNKNOWN, REPLAYED}`
- `SensorState(timestamp_skew_ms, object_confidence, object_pos, sensor_rate_hz=10.0)`
- `UGVState(state, hold_reason=None)` — `state ∈ {WAITING, READY_TO_MOVE, MOVING, HOLD, REROUTING, RECOVERY, MISSION_COMPLETE}`
- **`CANBusState(min_iat_ms, msg_rate_hz, unknown_id_count, secoc_valid, replay_suspected)`** — S1 UGV 내부버스
- **`LinkState(rssi_dbm, noise_floor_dbm, deauth_rate_hz, rogue_ap_suspected, cell_id_trusted, mavlink_signature_valid, unsigned_command_ratio)`** — S2/S3 RF+통신링크 (`snr_db` property)
- **`SwarmState(node_count, consensus_agreement, rogue_node_count, quarantined_node_count)`** — S3 군집 (optional, 단일차량=None)
- `MissionTick(t, scenario_id, uav, c2, mission, sensor, ugv, labels=[], can, link, swarm=None)`

모든 모델은 `to_dict()` / `from_dict()` 를 지원하며 JSON 직렬화가 가능하다.

## 2. Scoring (`scoring/`)

모든 점수는 `clamp(value, 0, 100)`, 반환은 `ScoreResult(name, score, reasons, features)`.

```python
def penalty(value, warn, critical, weight):
    if value <= warn: return 0.0
    if value >= critical: return weight
    return (value - warn) / (critical - warn) * weight
```

- **PNT Trust** — gps_ins_error_m(w35) · waypoint_deviation_m(w25) · timestamp_drift_ms(w20) · physical_violation_score(w20)
- **C2 Resilience** — latency_ms(w25) · packet_loss_window(w25) · heartbeat_gap_s(w20) · sequence_gap_count(w15) · stale_ratio(w15)
- **Route Integrity** — hash mismatch(-50) · command_source untrusted(-25) · geofence(-20) · waypoint_sequence invalid(-20)
- **Sensor Consistency** — timestamp_skew(w35) · (1-confidence)(w30) · pnt_sensor_distance(w25) · sensor_rate_drop(w10)
- **Bus Integrity (S1)** — CAN IAT<10ms(-45) · rate spike(-20) · unknown ID(-25) · SecOC invalid(-30) · replay(-20). 규칙 기반(CAN IDS).
- **Link Security (S2/S3)** — SNR<20dB(-40, 재밍) · deauth flood(-25) · rogue AP(-20) · untrusted cell(-25, LTE) · MAVLink 무서명(-25) · unsigned ratio(-25).
- **Swarm Integrity (S3)** — BFT: rogue > floor((n-1)/3)면 quorum 붕괴(-60) · consensus agreement 저하(-40).
- **Mission Risk** — `max(100-각 trust[pnt/c2/route/sensor/bus/link/swarm])` + coupling penalty. 0=안전, 100=매우 위험.

## 3. Policy Engine (`policy/*.yaml`, `agents/defense_agent.py`)

- 상태: `NORMAL, CAUTION, CONSTRAINED, DEGRADED, RECOVERY, AUTO_GOVERNED_RECOVERY` (`APPROVAL_REQUIRED` 금지)
- `PolicyEngine.decide_state_and_action(current_state, scores, tick, history) -> PolicyDecision`
- `PolicyEngine.authorize(action, context) -> PolicyDecision`, `select_fallback(action, context)`
- 모든 `PolicyDecision`: `allowed, selected_action, fallback_used, policy_rule, authorization='AUTO_POLICY', human_intervention=False`
- action 은 `action_allowlist.yaml` 에 있어야 실행 가능. threshold 미달 시 fallback 자동 선택.

## 4. Evidence Log (`utils/evidence_logger.py`)

- `results/evidence_log.jsonl` — append-only, record 마다 `previous_event_hash` / `event_hash` (sha256) hash chain.
- `canonical_json(obj)` : `sort_keys=True, separators=(',', ':')`.
- 필수 필드: scenario_id, t, agent, state_before, state_after, scores, trigger, action, policy_rule,
  authorization, human_intervention, evidence_count, reason, source_tick_hash.
- `verify_log_chain(path)` 로 무결성 검증. **매니페스트 사이드카**(`evidence_log.jsonl.manifest.json`, count+final_hash)를
  교차검증해 **tail 절단·전체 재작성**까지 탐지(내부 링크만 검사하면 놓침). 한계: 매니페스트는 out-of-band 보호 필요.

## 5. Metrics (`results/metrics.json`)

`human_intervention_count`(런타임 블로킹 개입) 와 `high_risk_auto_executed_without_approval` 는 항상 **0**(안전 불변식).
`manual_approval_count`/`autonomous_action_rate` 는 **게이트된 고위험 조치를 포함**해 계산되므로(게이트 발생 시 rate<1.0)
자율성이 정직하게 보고된다. 그 외 detected/missed_attack_events(ML 탐지는 **채널 귀속**으로 올바른 공격에만 크레딧),
mean_time_to_detect/respond_s, recovery_success, ugv_hold_count/ugv_resumed, normal_command_preservation_rate,
`nn_inference_only`(디스크 로드 시에만 True), evidence_log_complete, incident_report_generated.

**하이브리드/거버넌스 지표(신규):** `ml_anomaly_ticks`(ML flag tick 수), `sub_threshold_stealth_detected`(규칙이
놓친 은밀공격을 ML이 탐지했는가), `high_risk_actions_gated`(운용자 승인 대기로 보류된 고위험 조치 수),
`agent_trust_guard_blocks`(AgentTrustGuard 차단 수).

## 6. Hybrid detection (F1) — `scoring/anomaly_detector.py`

- `ResidualAnomalyDetector.fit(normal_ticks, waypoints)` : 정상비행 GPS-INS 잔차의 baseline(mean/σ)을 **학습**.
- `.update(tick, waypoints) -> AnomalyResult` : 표준화 잔차에 대한 one-sided **CUSUM**(k=0.5, h=4.0). σ floor 1.0 m.
- **자문 전용**: 결과는 `ObservationResult.ml_anomaly` 로만 전달되고 `evidence_count`/rule triggers 에 섞이지 않는다.
  정책은 규칙이 모두 침묵할 때만 `ML_ANOMALY_ADVISORY` 로 CAUTION+`collect_more_logs` 까지만 올릴 수 있다(규칙-AND).
- `.model_card()` : 재현성용 baseline + `model_hash` (증거체인에 기록).

## 6b. 통합 신경망 탐지기 — `ml/sim_detector.py`, `ml/autoencoder.py`

- `Autoencoder` : numpy로 순전파·역전파·Adam·MSE 재구성손실을 직접 구현(torch 없음). 입력 ±8σ winsorize.
- `SimNeuralDetector` : 전 관측상태 **23차원**(PNT·C2·센서·CAN·링크·mission·swarm)에 대한 단일 오토인코더.
  **1회 학습→저장(`ml/models/sim_ae.json`)→로드-추론 전용**. `metrics["nn_inference_only"]` 는 디스크 로드 시에만 True.
- `.update(tick) -> NNAnomaly` : 재구성오차 > 임계값이면 이상. **채널 귀속**: 표준화 입력편차 \|z\|를 채널별 합산해
  이상이 어느 채널에서 왔는지 태그(`channels`) → JudgeAgent 가 공격 채널과 매칭해 **올바른 공격에만** 탐지 크레딧.
- **자문 전용**: CUSUM과 동일하게 `ml_anomaly` 채널로만 전달(규칙-AND, CAUTION 상한).

## 6c. 학습형 RL 적대자 (Red) — `ml/rl_red.py`, `ml/rl_red_deep.py`, `ml/qnet.py`

- 환경 `RedEnv` : sim + blue 파이프라인. 상태=blue 신뢰점수, 행동=(채널×강도), 보상=`mission_risk − 25·신규규칙탐지`.
- `q_learn` : tabular Q-learning(종료스텝 부트스트랩 마스킹). `train`(DQN) : 경험재생 + 타깃망, `QNet` numpy 역전파.
- **1회 학습→저장(`red_q.json`/`red_dqn.json`)→추론 전용**. `QRedPolicy`/`DeepQRedPolicy` 가 그리디로 구동.
- 실측: deep 3975 > tabular ~3748 > 랜덤 3256 (이론천장 4000). 소형 환경이라 ~600 에피소드에서 천장 수렴(정직).

## 7. Governance gate (F3) — `agents/defense_agent.py`

- `PolicyEngine.requires_human_approval(action)` : `requires_approval: true` 또는 `risk_level == high` 이면 True.
- `DefenseAgent(approval_fn=...)` : 고위험 액션에 대해 `approval_fn` 이 False(기본, 운용자 미연결)면 **실행하지 않고**
  `gated_actions` 로 기록 + `hold_ugv` 로 make-safe. `authorization="PENDING_HUMAN_APPROVAL"`, 논블로킹.
- 증거체인 허용 authorization: `AUTO_POLICY`, `PENDING_HUMAN_APPROVAL` (`human_intervention` 은 항상 False 유지).

## 8. 성공 기준 (시나리오별)

- `combined_attack.json`: `NORMAL→CAUTION→CONSTRAINED→RECOVERY→NORMAL`, UGV HOLD 후 자동 resume, hash mismatch 자동 reject/restore, 안전 count 0, results/* 파일 생성, `false_positive_count==0`.
- `stealth_pnt_drift.json`: 규칙 침묵(pnt trigger 없음), `sub_threshold_stealth_detected==true`, `missed_attack_events==0`.
- `critical_no_recovery.json`: `safe_return` 이 `high_risk_actions_gated>=1` 로 보류, `high_risk_auto_executed_without_approval==0`.
