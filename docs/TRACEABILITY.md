# Traceability Matrix — Threat → Defense → AI Agent → Evidence

This document follows the DoD **Cyber Table Top** / **Mission Engineering** traceability
template (threat → observable signal → mission impact → defense control → AI agent role →
evidence) and maps every row to the **actual code** in this repository and to the relevant
public knowledge bases (MITRE ATT&CK/ATLAS/D3FEND/EMB3D/SPARTA) and NIST profiles.

It is the single artifact that ties the attack scenarios (§4), the defense architecture (§5),
and the AI-agent design (§6) of the report together. Every "Evidence" cell is a file the
system actually produces in `results/`.

---

## 1. Mission Thread (critical-function view)

| Mission Step | Critical Function | Asset | Trust Boundary | Failure Mode | Mission Effect |
|---|---|---|---|---|---|
| PNT-based move | waypoint navigation | GNSS / IMU-INS | PNT source ↔ autopilot | PNT trust degradation | route deviation, RTB risk |
| C2 link | command + telemetry | GCS ↔ MAVLink/Radio | GCS ↔ vehicle | latency / loss / replay | operator SA loss, control lag |
| Sensor collect | recon perception | Camera/IR/LiDAR | sensor ↔ onboard AI | timestamp skew / spoof | wrong AI confidence |
| **AI judgement** | anomaly analysis + response recommendation | AI agents / model / logs | AI runtime ↔ policy engine | prompt / tool / memory / log attack | wrong recommendation, evidence loss |

## 2. AI Defense Agent roles (authority-limited)

Modelled on the DoD reference 5-agent split. Each agent's authority is **bounded in code**.

| Agent (code) | Input | Output | Authority limit |
|---|---|---|---|
| **ObserverAgent** (`agents/observer_agent.py`) | tick: PNT/C2/sensor/mission | 5 trust scores + triggers | read-only, mutates nothing (asserted by `test_observer_takes_no_action`) |
| **ResidualAnomalyDetector** (`scoring/anomaly_detector.py`) | GPS-INS residual series | anomaly flag (advisory) | advisory only; **never** authorises an action |
| **PolicyEngine** (`agents/defense_agent.py`) | scores + evidence + ml flag | state + allow-listed action | deterministic; allowlist + thresholds only |
| **DefenseAgent (F3 gate)** (`agents/defense_agent.py`) | policy decision | executed / **gated** action | high-risk actions require operator approval |
| **AgentTrustGuard** (`agents/agent_trust_guard.py`) | prompt / tool / memory input | allow / quarantine / block | screens the agent's own inputs; invokes no real tool |
| **JudgeAgent / EvidenceLogger** (`agents/judge_agent.py`, `utils/evidence_logger.py`) | all decisions | metrics + append-only hash chain | append-only, delete-forbidden + manifest (count/final-hash) catches tail-truncation |

## 2b. Learned-AI components (real training, all advisory or adversary-side)

| Component (code) | Type | Trained on | Role / authority |
|---|---|---|---|
| **Unified NN detector** (`ml/sim_detector.py`, `ml/autoencoder.py`) | numpy autoencoder (real backprop/Adam) | sim normal telemetry (23-dim), 1× offline → **inference-only** | Detects ALL attack surfaces; **advisory** (rule-AND, may only raise CAUTION). Anomaly is channel-attributed (\|z\|) so the judge credits the RIGHT attack. |
| **Public-data validation NNs** (`ml/train_syncan.py`, `ml/train_can_frame.py`) | same autoencoder | **SynCAN** + **can-train-and-test** (public) | Proof-of-method on real data (different feature spaces). Honest: SynCAN plateau AUC 0.83 / flooding 0.76. |
| **RL adversary — tabular** (`ml/rl_red.py`) | tabular Q-learning | self-play vs blue → **inference-only** | RED side. Learns (channel, intensity) to maximise damage while evading rules. |
| **RL adversary — deep** (`ml/rl_red_deep.py`, `ml/qnet.py`) | numpy DQN (replay + target net) | self-play vs blue (continuous state) → inference-only | RED side. Beats tabular + random (live-tested); converges at the small env's ceiling (honest). |
| **LLM analysis agent** (`agents/llm_analysis_agent.py`) | Claude opus-4-8 (or deterministic fallback) | — (inference) | **Advisory only** (no action authority). Runs in `demo.py`/`tools/llm_demo.py`; screened by AgentTrustGuard (F4). |

## 3. Threat → Defense → Evidence traceability

Legend for the detection layer: **R** = deterministic rule/threshold, **M** = learned ML
residual detector (F1), **C** = crypto/provenance guard (F4).

| # | Threat (observable) | ATT&CK/ATLAS/EMB3D/SPARTA | Detect | Defense control (code) | AI role | Evidence file |
|---|---|---|---|---|---|---|
| T1 | **Overt GPS spoof / drift** — GPS-INS error > 3 m | ATT&CK ICS **T0830** (MitM), EMB3D sensor-spoof | R | `compute_pnt_trust` → PNT<80 → `EARLY_DEGRADATION`/`MULTI_EVIDENCE_RISK` → `hold_ugv` | Observer→Policy | `evidence_log.jsonl`, `metrics.json` |
| T2 | **Stealth sub-threshold GPS drift** — held < 3 m (rules silent) | same, adaptive (Jung 2025 EKF-evasion) | **M** | `ResidualAnomalyDetector` CUSUM → `ML_ANOMALY_ADVISORY` → CAUTION + `collect_more_logs` | AnomalyDetector→Policy | `evidence_log.jsonl` (agent=`AnomalyDetector`) |
| T3 | **C2 latency / packet loss / replay** — latency↑, heartbeat gap, stale ratio | ATT&CK ICS **T0814** (DoS), **T0830** | R | `compute_c2_resilience` → C2<80 → `state_resync`/`discard_stale_messages` | Observer→Policy | `agent_actions.jsonl` |
| T4 | **Mission-plan tamper** — hash mismatch, `GCS_UNAUTH` source | ATT&CK ICS **T0855** (unauth cmd), **T1495** | R + **C** | `compute_route_integrity` → `ROUTE_INTEGRITY_CRITICAL` → `reject_mission_update` + `restore_verified_plan`; **AgentTrustGuard** provenance block | Observer→Policy + Guard | `evidence_log.jsonl` (agent=`AgentTrustGuard`) |
| T5 | **Sensor timestamp skew / confidence drop** | EMB3D sensor, ATT&CK **T0830** | R | `compute_sensor_consistency` → triggers | Observer→Policy | `mission_timeline.jsonl` |
| T6 | **Unrecoverable PNT+C2 loss** — risk ≥ 85, no restore path | mission-impact coupling | R | `CRITICAL_RISK` proposes `safe_return` → **F3 gate holds for approval** + make-safe HOLD | Policy→Governance | `evidence_log.jsonl` (authz=`PENDING_HUMAN_APPROVAL`) |
| T7 | **Agentic-AI misuse** — prompt injection / unauthorized tool / memory poisoning | **MITRE ATLAS** (AML.T0051/T0053), CISA Agentic-AI | **C** | `AgentTrustGuard.validate_prompt/validate_tool_call/validate_memory_write` (allowlist + provenance + content screen) | Guard | `evidence_log.jsonl` (agent=`AgentTrustGuard`) |
| T8 | **Unrecoverable tamper** — plan tampered AND verified backup wiped (restore impossible) | ATT&CK ICS **T0855/T1495**, ATLAS (data destroy) | R | `ROUTE_UNRECOVERABLE` proposes `mission_abort` → **F3 gate** + make-safe HOLD (does NOT livelock in RECOVERY) | Policy→Governance | `evidence_log.jsonl` (authz=`PENDING_HUMAN_APPROVAL`) |
| T9 | **Detector fit-window poisoning** — attack present during "learn normal" | **MITRE ATLAS** AML.T0020 (poison training data), NIST AI 100-2e2025 | **M** | `ResidualAnomalyDetector.fit` physics-prior integrity check rejects a poisoned baseline (`fit_integrity_ok=false`) | AnomalyDetector | `evidence_log.jsonl` (model card `fit_integrity_ok`) |
| T10 | **UGV CAN bus attack (S1)** — high-freq injection (IAT→5 ms) + replay (SecOC MAC fail) | ATT&CK ICS **T0814/T0846**, EMB3D bus; SecOC | R | `compute_bus_integrity` (CAN timing/whitelist IDS) → `BUS_INTEGRITY_CRITICAL` → `isolate_can_segment` + recover | Observer→Policy | `scenarios/ugv_can_attack.json`, `evidence_log.jsonl` |
| T11 | **RF jamming (S3)** — RSSI collapse + noise rise (SNR↓), distinct from packet loss | ATT&CK ICS **T0814**; EW | R | `compute_link_security` (SNR) → `RF_LINK_CRITICAL` → `switch_frequency` (freq hop) | Observer→Policy | `scenarios/link_attack.json` |
| T12 | **WiFi/BT takeover + LTE/5G spoof + MAVLink inject (S2/S3)** — deauth/rogue-AP, IMSI-catcher, unsigned cmd | ATT&CK **T1557/T0855**; MAVSec, DroneID | R | `compute_link_security` (deauth/cell/signature) → `switch_frequency` / re-associate | Observer→Policy | `scenarios/link_attack.json` |
| T13 | **Swarm consensus attack (S3)** — rogue nodes > BFT tolerance poison consensus | ATT&CK **T1495**; BFT (n≥3f+1) | R | `compute_swarm_integrity` (BFT quorum) → `SWARM_BFT_BROKEN` → `isolate_swarm_node` | Observer→Policy | `scenarios/swarm_attack.json` |

## 4. Defense control → NIST CSF / D3FEND mapping

| Control | NIST CSF 2.0 function | MITRE D3FEND (counter) |
|---|---|---|
| 5 trust scores + ML residual | **Detect** (DE.CM) | Network/Platform Monitoring |
| reject_mission_update / restore_verified_plan | **Protect / Respond** (PR.DS, RS.MI) | Message Authentication, Restore |
| hold_ugv / switch_degraded_mode / safe_return | **Respond** (RS.MI) | Operational Restriction |
| F3 human-on-the-loop gate | **Govern** (GV) | Human-on-the-loop authorization |
| append-only hash-chained evidence | **Govern** (GV.OC), auditability | Evidence Preservation |
| AgentTrustGuard | **Protect** (PR.AA) | Input Validation, Tool-use Restriction |

## 5. Safety invariants (machine-checked)

These are asserted by `pytest` (see `tests/`), not merely claimed:

- **No runtime blocking on a human** — forbidden-string scan (`test_project_rules.py`); no `input()`/`wait_for_operator`.
- **No high-risk action auto-executes without approval** — `high_risk_auto_executed_without_approval == 0` on every scenario, incl. `safe_return` (T6) and `mission_abort` (T8) (`test_high_risk_actions_are_gated`, `test_unrecoverable_tamper_escalates_not_livelocks`).
- **No RECOVERY livelock** — an unrecoverable tamper escalates to a governed `mission_abort` instead of looping forever (`test_unrecoverable_tamper_escalates_not_livelocks`).
- **ML fit-window integrity** — a poisoned "learn-normal" window is rejected via the physics prior, so poisoning cannot blind the detector (`test_fit_window_integrity_rejects_poisoned_baseline`).
- **ML is advisory only** — the ML channel never touches `evidence_count`/rule triggers; it can at most raise CAUTION (`test_ml_channel_does_not_break_combined_recovery`, `false_positive_count == 0`).
- **Evidence chain integrity** — sha256 hash chain verified (`verify_log_chain`, `evidence_log_complete`).
- **Reproducibility** — same seed ⇒ identical run; detector `model_hash` recorded (`test_model_card_is_reproducible_and_hashed`).

See [STANDARDS.md](STANDARDS.md) for the full public-standard mapping and [SAFETY.md](SAFETY.md)
for the implement/never-implement boundary.
