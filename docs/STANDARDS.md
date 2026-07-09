# Standards Mapping & Design Rationale

This system is a **layered, defense-in-depth** architecture for UAV/UGV mission assurance:

```
physics/rule 1st-line detection  →  learned ML residual detection (F1, advisory)
        →  deterministic policy + allowlist (safety-critical actuation)
        →  human-on-the-loop gate for high-risk actions (F3, governance)
        →  append-only hash-chained evidence  +  agent self-defense (F4)
```

Every design choice below is **evidence-based**, not stylistic. The core thesis — *keep the
control loop deterministic; put ML/LLM only in the advisory/governance layers* — is what the
public standards and the current literature converge on.

## 1. Public standards mapped to the implementation

| Domain | Standard | How this system applies it |
|---|---|---|
| Cyber framework | **NIST CSF 2.0** | Govern/Identify/Protect/Detect/Respond mapped in [TRACEABILITY.md](TRACEABILITY.md) §4 |
| AI risk | **NIST AI RMF 1.0** | detector `model_card()` (Measure), advisory-only + gate (Govern), evidence chain (auditability) |
| AI attacks | **NIST AI 100-2e2025**, **MITRE ATLAS** | AgentTrustGuard screens prompt-injection / tool-misuse / memory-poisoning (ATLAS AML.T0051/T0053) |
| PNT integrity | **NIST IR 8323 (PNT Profile)** | PNT Trust from GPS-INS residual + timestamp drift; ML CUSUM on the same residual |
| Agentic AI | **CISA/NSA "Careful Adoption of Agentic AI"** | tool allowlist, least privilege, provenance quarantine, append-only evidence |
| AI in OT | **CISA "Secure Integration of AI in OT"** | AI as advisory over a deterministic OT control core; make-safe over hard block |
| Responsible AI | **DoD Responsible AI (Governable principle)** | high-risk actions are operator-gated; system is disable-able and fully traceable |
| Embedded threats | **MITRE EMB3D** | sensor/bus/PNT-receiver failure modes in the threat model |
| Interop (context) | **STANAG 4586 / JAUS (SAE AS-4)** | UAV/UGV C2 interop framing for the mission thread |

## 2. Why the control loop is deterministic (not ML/LLM)

**Certification.** No current airworthiness/safety standard offers a path to certify a
non-deterministic ML/LLM component in a flight- or safety-critical control loop. DO-178C
requires deterministic behavior and bidirectional requirements↔code traceability, which
ML's statistical mapping does not satisfy; published ML certification reaches only DAL D
(research DAL C), never DAL A. EASA's AI Concept Paper (Issue 2) has no learning-assurance
criteria for generative/LLM safety functions; the FAA AI roadmap mandates a risk-based,
low-risk-first path. → The safety-critical actuation therefore stays in
`scoring/*` + `policy/*.yaml` (deterministic, reproducible, auditable).

*Sources:* RTCA DO-178C / DO-333; EASA AI Concept Paper Issue 2 (2023); FAA "Roadmap for AI
Safety Assurance" v1 (2024); MIL-STD-882E; ANSI/UL 4600.

## 3. Why ML is present but advisory-only (F1)

**The gap is real.** Fixed thresholds are structurally blind to a *gradual, sub-threshold*
drift held under the alarm level — demonstrated in `scenarios/stealth_pnt_drift.json` where
PNT Trust never leaves 100 yet the vehicle is being pulled off course. Adaptive spoofers can
keep an EKF innovation ratio < 1.0 with ~0.1 m / 0.1 s injections (Jung, Hong & Yoon,
arXiv:2506.08445, 2025). A learned change-detector closes exactly this gap.

**Why CUSUM-on-residual, not a deep net.** For GPS-spoof detection the *operational* state of
the art is physics/consistency monitoring (GPS-INS tight coupling + Kalman residual, RAIM,
C/N0/AoA), **not** deep learning — pure-ML detectors collapse out-of-distribution (TEXBAT
>99% → ~44% on DS7) and add an evasion/poisoning attack surface (NIST AI 100-2e2025; MITRE
ATLAS). Our detector is a one-sided CUSUM on the GPS-INS residual with a baseline *learned
from data*: same gradual-drift sensitivity, but deterministic, inspectable, embeddable, and
free of the OOD/certification liabilities of an LSTM/CNN.

**Adversarial-ML containment.** Because ML can itself be evaded/poisoned, three defenses apply:
(1) it is **rule-AND-gated** — the ML flag can only raise CAUTION + gather evidence
(`ML_ANOMALY_ADVISORY`), never move the UGV, so a false positive or adversarial evasion cannot
by itself actuate anything; (2) **fit-window integrity** — a poisoned "learn-normal" window
(attack present during training) is rejected against a physics prior (`fit_integrity_ok=false`,
baseline falls back to 0), so data-poisoning cannot blind the detector; (3) the fit sample and
`model_hash` are written to the evidence chain for audit.

**Known residual limitation (honest).** A determined attacker aware of the change-detector could
in principle use micro-pulse (inject/rest) bias to keep the CUSUM below threshold; the current
detector defends against *sustained* sub-threshold drift, not an adaptive pulse pattern. This is
the acknowledged adaptive-evasion frontier (Jung 2025) and is documented, not yet mitigated.

*Sources:* Humphreys et al. (ION GNSS 2008); MDPI Sensors 24(4):1116 (2024); Springer
Satellite Navigation (2026); Sommer & Paxson (IEEE S&P, test-of-time); Pendlebury et al.
TESSERACT (USENIX 2019).

## 4. Why no LLM in the loop

LLMs are reliable for single-shot, human-supervised aids (CTI correlation, alert summarization,
triage) but fail on multi-step autonomous strategy — they lose session context and
self-condition on their own errors (PentestGPT, USENIX Security 2024; "Illusion of Diminishing
Returns", 2025), and succumb to 26–41% of prompt injections (CyberSecEval 2). A DeepMind
evaluation over 12,000 real incidents finds current models mainly add *speed/scale*, not
breakthrough capability (arXiv:2503.11917). → No LLM authorises or executes any action here.
If an LLM is later added for **report narration only**, `agents/explanation_agent.py` already
isolates it (offline deterministic default, no execution authority) and `AgentTrustGuard`
(F4) screens its inputs.

## 5. Why high-risk actions are human-on-the-loop, not fully autonomous (F3)

Binding human-control norms (DoDD 3000.09) govern **lethal force**, so they do not *legally*
mandate a human for non-lethal cyber detect→block→recover. But the general DoD/NATO AI
principles require **governability, traceability, accountability**. The emerging best practice
splits authority by **reversibility**: reversible actions run autonomously at machine speed;
irreversible/high-impact actions (here `safe_return`, `mission_abort`) are gated for async
operator approval while the system makes-safe with a reversible HOLD. This is *non-blocking*
(the loop never waits on a human), so it preserves machine-speed response **and** oversight.

*Sources:* DoDD 3000.09 (2023); DoD AI Ethical Principles (2020, "Governable"); NATO
Principles of Responsible Use (2021); CRS IF11150.

## 6. What is deliberately NOT implemented

No real RF/GNSS transmission, no live network attack, no real vehicle control. All attacks are
in-memory `MissionTick` field mutations. See [SAFETY.md](SAFETY.md). This aligns with the
reference guidance to use synthetic data / SITL-mock environments rather than live effects.
