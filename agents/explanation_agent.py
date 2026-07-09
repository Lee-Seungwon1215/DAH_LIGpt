"""Ticket 14 -- ExplanationAgent (incident summary only).

An LLM (or a deterministic mock) may generate a human-readable incident summary. This
output is **advisory only**: it is inserted into the report and NEVER used to authorize
or execute any action. All control decisions remain with the deterministic Policy Engine.

The default MockExplanationAgent needs no API key, so tests and demos always pass.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class ExplanationAgent(ABC):
    @abstractmethod
    def summarize(self, *, scenario: dict, timeline: list[dict], actions: list[dict],
                  attack_events: list) -> str:
        ...


class MockExplanationAgent(ExplanationAgent):
    """Deterministic, offline incident summary built from run data."""

    def summarize(self, *, scenario: dict, timeline: list[dict], actions: list[dict],
                  attack_events: list) -> str:
        scenario_id = scenario.get("scenario_id", "unknown")
        lines: list[str] = []
        lines.append(
            f"Scenario `{scenario_id}`: the Red Agent injected {len(attack_events)} synthetic "
            f"attack event(s) (mock state-field mutations only)."
        )

        if attack_events:
            lines.append("Attack timeline:")
            for ev in attack_events:
                lines.append(f"- t={ev.t:.0f}s: {ev.event} ({ev.kind}).")

        if timeline:
            def _min(metric: str) -> float:
                return min(e["scores"].get(metric, 100) for e in timeline)
            lines.append(
                "Lowest trust scores observed — "
                f"PNT {_min('pnt_trust'):.0f}, C2 {_min('c2_resilience'):.0f}, "
                f"Route {_min('route_integrity'):.0f}, Sensor {_min('sensor_consistency'):.0f}; "
                f"peak Mission Risk {max(e['scores'].get('mission_risk', 0) for e in timeline):.0f}."
            )

        if actions:
            lines.append("Autonomous policy actions (AUTO_POLICY):")
            for a in actions:
                lines.append(f"- t={a.get('t', 0):.0f}s: {a.get('action')} via {a.get('policy_rule')}.")
        else:
            lines.append("No policy actions were required.")

        resumed = any(a.get("action") == "resume_ugv" for a in actions)
        final = timeline[-1] if timeline else {}
        lines.append(
            f"Outcome: final state {final.get('state', 'n/a')}, UGV {final.get('ugv_state', 'n/a')}; "
            f"automatic recovery {'succeeded' if resumed else 'not required'}."
        )
        lines.append(
            "NOTE: this narrative is advisory only. Every action above was authorized by the "
            "deterministic Policy Engine, not by this summary."
        )
        return "\n".join(lines)


def get_explanation_agent(prefer_llm: bool = False) -> ExplanationAgent:
    """Return an explanation agent. Falls back to the offline mock when no LLM is available.

    A real LLM-backed agent could be plugged in here for richer prose; it would still only
    produce report text and would never gain execution authority.
    """
    if prefer_llm:
        try:  # pragma: no cover - optional, environment-dependent
            return _LLMExplanationAgent()
        except Exception:
            return MockExplanationAgent()
    return MockExplanationAgent()


class _LLMExplanationAgent(ExplanationAgent):  # pragma: no cover - optional path
    """Optional LLM-backed summary. Requires an API key; otherwise delegates to the mock.

    Kept deliberately thin and side-effect-free at import time so the project never
    depends on network access. Summary text is advisory only.
    """

    def __init__(self):
        import os
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("no ANTHROPIC_API_KEY; use MockExplanationAgent")
        self._fallback = MockExplanationAgent()

    def summarize(self, **kwargs) -> str:
        # A real implementation would call the Claude API here to rewrite the mock
        # summary into richer prose. We keep the deterministic summary to stay offline.
        return self._fallback.summarize(**kwargs)
