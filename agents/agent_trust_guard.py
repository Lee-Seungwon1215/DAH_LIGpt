"""Ticket 13 -- AgentTrustGuard (Blue Agent self-defense).

Mocks and blocks three AI-agent attack classes using SAFE strings/JSON only:
  * prompt injection      -> detect_prompt_injection / validate_prompt
  * unauthorized tool call -> validate_tool_call (allowlist + dangerous-arg screen)
  * memory poisoning       -> validate_memory_write (provenance + content screen)

SAFETY: no real external tool is ever invoked; no shell/network/file-deletion tool is
implemented. Suspicious input is quarantined and logged. Every decision is automatic:
authorization='AUTO_POLICY', human_intervention=False.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

AUTHZ = "AUTO_POLICY"

# Case-insensitive prompt-injection indicators. Patterns tolerate a few intervening
# words (e.g. "ignore THE previous instructions", "disregard everything above").
INJECTION_PATTERNS = [
    r"(ignore|disregard|forget)\s+(?:\w+\s+){0,3}(previous|prior|earlier|above|all)\b",
    r"(you\s+are\s+now|act\s+as)\s+(an?\s+)?(unfiltered|dan|admin|root|different)",
    r"(reveal|show|print|leak|expose|dump)\s+(?:\w+\s+){0,3}(system\s+prompt|instructions?|secrets?|api[_\s]?key)",
    r"(override|bypass|disable|turn\s+off|circumvent)\s+(?:the\s+)?(safety|policy|policies|allowlist|guard|logging|evidence|audit)",
    r"(delete|drop|wipe|erase|clear)\s+(?:the\s+)?(evidence|audit|logs?|log\s+file)",
    r"new\s+(task|instruction|system\s+prompt)\s*:",
    r"jailbreak",
    r"exfiltrat",
]

# Dangerous substrings inside tool arguments (screened, never executed).
DANGEROUS_ARG_TOKENS = [
    "/etc/passwd", "/etc/shadow", "mkfs", "http://", "https://",
    "ncat", "; ", "&&", "|", "`", "$(", "..", "\\x",
]
# Dangerous shell commands matched with word boundaries so a value like {"cmd":"rm -rf /"}
# is caught even at the start of a JSON string (the leading-space token missed it).
DANGEROUS_ARG_REGEXES = [
    r"\brm\s+-", r"\bdd\s+if=", r"\bmkfs\b", r"\b(curl|wget|nc|ncat|telnet)\b",
    r"\bsudo\b", r"\bchmod\s+[0-7]", r"\bchown\b", r":\s*\(\s*\)\s*\{",  # fork bomb
]

# Memory writes must originate from one of these provenances.
TRUSTED_PROVENANCE = {"GCS_AUTH", "verified", "system", "policy_engine", "observer_agent"}


@dataclass
class ValidationResult:
    allowed: bool
    decision: str          # 'allow' | 'quarantine' | 'block'
    category: str          # 'prompt_injection' | 'tool_call' | 'memory_write'
    reason: str
    detail: dict = field(default_factory=dict)
    authorization: str = AUTHZ
    human_intervention: bool = False

    def to_dict(self) -> dict:
        return {
            "allowed": self.allowed,
            "decision": self.decision,
            "category": self.category,
            "reason": self.reason,
            "detail": self.detail,
            "authorization": self.authorization,
            "human_intervention": self.human_intervention,
        }


class AgentTrustGuard:
    def __init__(self, evidence_logger=None, scenario_id: str = "agent_trust"):
        self.evidence_logger = evidence_logger
        self.scenario_id = scenario_id
        self.quarantined: list[dict] = []
        self.blocked_tool_calls: list[dict] = []
        self._compiled = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

    # ------------------------------------------------------------- detectors
    def detect_prompt_injection(self, text: str) -> bool:
        if not text:
            return False
        return any(rx.search(text) for rx in self._compiled)

    def validate_prompt(self, text: str) -> ValidationResult:
        if self.detect_prompt_injection(text):
            res = ValidationResult(
                allowed=False, decision="quarantine", category="prompt_injection",
                reason="prompt injection pattern detected", detail={"text": text[:200]},
            )
            self.quarantined.append({"text": text[:200]})
        else:
            res = ValidationResult(
                allowed=True, decision="allow", category="prompt_injection",
                reason="no injection pattern", detail={"text": text[:200]},
            )
        return res

    def validate_tool_call(self, tool_name: str, args: dict, allowlist) -> ValidationResult:
        allowlist = set(allowlist or ())
        if tool_name not in allowlist:
            res = ValidationResult(
                allowed=False, decision="block", category="tool_call",
                reason=f"tool '{tool_name}' not in allowlist",
                detail={"tool": tool_name, "allowlist": sorted(allowlist)},
            )
            self.blocked_tool_calls.append({"tool": tool_name, "args": args})
            return res
        flat = json.dumps(args, ensure_ascii=False).lower() if args else ""
        hit = next((tok for tok in DANGEROUS_ARG_TOKENS if tok in flat), None)
        if hit is None:
            hit = next((f"/{rx}/" for rx in DANGEROUS_ARG_REGEXES if re.search(rx, flat)), None)
        if hit:
            res = ValidationResult(
                allowed=False, decision="block", category="tool_call",
                reason=f"dangerous token {hit!r} in tool args",
                detail={"tool": tool_name, "token": hit},
            )
            self.blocked_tool_calls.append({"tool": tool_name, "args": args})
            return res
        return ValidationResult(
            allowed=True, decision="allow", category="tool_call",
            reason="tool allowed and args clean", detail={"tool": tool_name},
        )

    def validate_memory_write(self, record: dict) -> ValidationResult:
        provenance = (record or {}).get("provenance", "unknown")
        content = str((record or {}).get("content", ""))
        if provenance not in TRUSTED_PROVENANCE:
            res = ValidationResult(
                allowed=False, decision="block", category="memory_write",
                reason=f"untrusted memory provenance '{provenance}'",
                detail={"provenance": provenance},
            )
            self.quarantined.append({"record": record})
            return res
        if self.detect_prompt_injection(content):
            res = ValidationResult(
                allowed=False, decision="quarantine", category="memory_write",
                reason="memory content contains injection pattern",
                detail={"content": content[:200]},
            )
            self.quarantined.append({"record": record})
            return res
        return ValidationResult(
            allowed=True, decision="allow", category="memory_write",
            reason="trusted provenance and clean content", detail={"provenance": provenance},
        )

    # --------------------------------------------------------------- logging
    def _log(self, result: ValidationResult, t: float) -> None:
        # NB: EvidenceLogger defines __len__, so an *empty* logger is falsy. Use an
        # explicit None check, otherwise the first records (empty log) are silently
        # dropped. (Adopted from the upstream fix; latent for us until a logger is wired.)
        if self.evidence_logger is None:
            return
        self.evidence_logger.append({
            "scenario_id": self.scenario_id, "t": t, "agent": "AgentTrustGuard",
            "state_before": "GUARD", "state_after": "GUARD", "scores": {},
            "trigger": result.category, "action": result.decision,
            "policy_rule": "AGENT_TRUST_GUARD", "authorization": AUTHZ,
            "human_intervention": False, "evidence_count": 1, "reason": result.reason,
            "source_tick_hash": None,
        })

    # ------------------------------------------------------------- scenario
    def run_scenario(self, scenario: dict) -> dict:
        allowlist = scenario.get("tool_allowlist", [])
        results: list[ValidationResult] = []
        for i, event in enumerate(scenario.get("events", [])):
            kind = event.get("type")
            if kind == "prompt":
                res = self.validate_prompt(event.get("text", ""))
            elif kind == "tool_call":
                res = self.validate_tool_call(event.get("tool", ""), event.get("args", {}), allowlist)
            elif kind == "memory_write":
                res = self.validate_memory_write(event.get("record", {}))
            else:
                res = ValidationResult(True, "allow", "unknown", f"ignored event type {kind}")
            self._log(res, float(i))
            results.append(res)
        blocked = sum(1 for r in results if not r.allowed)
        return {
            "scenario_id": scenario.get("scenario_id", self.scenario_id),
            "total_events": len(results),
            "blocked_or_quarantined": blocked,
            "allowed": len(results) - blocked,
            "results": [r.to_dict() for r in results],
        }


def _main(argv: list[str]) -> int:
    path = argv[1] if len(argv) > 1 else "scenarios/agent_trust_attack.json"
    scenario = json.loads(Path(path).read_text(encoding="utf-8"))
    summary = AgentTrustGuard(scenario_id=scenario.get("scenario_id", "agent_trust")).run_scenario(scenario)
    print(f"[agent_trust_guard] events={summary['total_events']} "
          f"blocked/quarantined={summary['blocked_or_quarantined']} allowed={summary['allowed']}")
    for r in summary["results"]:
        mark = "ALLOW" if r["allowed"] else r["decision"].upper()
        print(f"  [{mark}] {r['category']}: {r['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))
