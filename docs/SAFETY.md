# SAFETY — 안전 범위와 구현 제외 항목

본 프로젝트는 **안전하고 반복 가능한 사이버보안 실험**을 위한 Mock Simulator 입니다.
아래 원칙은 코드·테스트·문서 전체에 강제됩니다. `tests/test_project_rules.py` 가 금지 문자열을
자동 스캔하여 위반 시 pytest 를 실패시킵니다.

## 1. 절대 제약 (Master Context)

1. 실제 RF 재밍, GPS spoofing 송출, GNSS 신호 생성/송출, 외부 네트워크 공격, 실물 기체 제어는 **구현하지 않는다.**
2. 공격은 Mock Simulator 의 JSON 상태 필드 조작으로만 모사한다.
3. 런타임 사람 개입은 없어야 한다.
4. `input()`, `wait_for_operator_approval()`, `PENDING_HUMAN_APPROVAL`, `APPROVAL_REQUIRED` 상태를 만들지 않는다.
5. 고위험 action 도 사람이 아니라 policy threshold 와 evidence threshold 로 자동 승인한다.
6. 조건이 부족하면 사람에게 묻지 말고 fallback action 을 선택한다.
7. 모든 action 에는 `authorization='AUTO_POLICY'`, `human_intervention=false` 를 기록한다.
8. 모든 판단과 action 은 `evidence_log.jsonl` 에 append-only 방식으로 남긴다.
9. PNT Trust, C2 Resilience, Route Integrity, Mission Risk, 상태 전이는 LLM 이 아니라 **결정론적 코드**가 계산한다.
10. LLM 은 선택 사항이며, 사용하더라도 incident summary 와 설명 생성에만 사용한다. 실행 허가는 Policy Engine 이 한다.

## 2. 구현 제외 (절대 구현하지 않음)

- 실제 RF 재밍
- 실제 GPS/GNSS spoofing 신호 송출
- SDR 송신 코드 (`gps-sdr-sim`, `hackrf_transfer`, `uhd_tx` 등)
- 외부 네트워크 침투
- 실제 MAVLink 명령 주입
- 실물 드론/로봇 제어
- 공격 도구 설치/실행 자동화
- 런타임 사람 승인 대기

## 3. 공격 모사 방식

모든 "공격"은 `MissionTick` dataclass 내부 필드 변경일 뿐입니다.

| 공격 개념 | 실제 구현 | 실제로 하지 않는 것 |
|---|---|---|
| PNT drift | `uav.gps_pos`, `uav.gps_time_offset_ms` 값 변경 | GNSS 신호 송출 |
| C2 latency/loss | `c2.latency_ms`, `c2.packet_loss_window` 등 값 변경 | 실제 패킷 조작/재밍 |
| Mission mismatch | `mission.current_hash` 문자열 변경 | 실제 명령 주입 |
| Sensor skew | `sensor.timestamp_skew_ms` 값 변경 | 실제 센서 하드웨어 접근 |
| Agent Trust 공격 | 안전한 문자열/JSON 이벤트 | 실제 악성코드/tool 실행 |

## 4. 자율 운용 원칙

- `runtime.human_intervention = forbidden`
- `operator_role = audit_only`
- `manual_override_required = false`
- 증거가 약하면 약한 조치를, 강하면 제한·복구 조치를 **자동** 실행한다.
- threshold 미달 시 사람에게 묻지 않고 fallback action 을 자동 선택한다.
