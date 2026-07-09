"""Ticket 14 -- ExplanationAgent tests (advisory-only, no API key needed)."""
from __future__ import annotations

import run_demo
from agents.explanation_agent import MockExplanationAgent, get_explanation_agent


def test_mock_summary_has_key_content(tmp_path):
    result = run_demo.run("scenarios/combined_attack.json", results_dir=tmp_path, verbose=False)
    summary = MockExplanationAgent().summarize(
        scenario={"scenario_id": "combined_attack_demo_01"},
        timeline=result["timeline"], actions=result["actions"],
        attack_events=[],
    )
    assert isinstance(summary, str)
    assert "AUTO_POLICY" in summary
    assert "advisory only" in summary


def test_run_demo_succeeds_without_explanation(tmp_path):
    # explain=False must still produce a valid report + metrics.
    result = run_demo.run("scenarios/combined_attack.json", results_dir=tmp_path,
                          verbose=False, explain=False)
    assert (tmp_path / "incident_report.md").is_file()
    assert result["metrics"]["human_intervention_count"] == 0


def test_explanation_does_not_change_control_decisions(tmp_path):
    # The same scenario must produce identical policy actions whether or not a summary
    # is generated -- proving the explanation never authorizes/alters control.
    with_expl = run_demo.run("scenarios/combined_attack.json", results_dir=tmp_path / "a",
                             verbose=False, explain=True)
    without_expl = run_demo.run("scenarios/combined_attack.json", results_dir=tmp_path / "b",
                                verbose=False, explain=False)
    actions_a = [(a["t"], a["action"]) for a in with_expl["actions"]]
    actions_b = [(a["t"], a["action"]) for a in without_expl["actions"]]
    assert actions_a == actions_b


def test_get_explanation_agent_defaults_to_mock():
    assert isinstance(get_explanation_agent(), MockExplanationAgent)
    # even when preferring an LLM, with no API key it must fall back to the mock
    assert isinstance(get_explanation_agent(prefer_llm=True), MockExplanationAgent)
