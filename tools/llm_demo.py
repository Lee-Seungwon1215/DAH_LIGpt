"""Run the LLM analysis agent on one scenario and print the result.

Clearly shows whether a REAL Claude call was made or the deterministic fallback ran
(the fallback is a safety net, NOT a substitute for the LLM). To get the real LLM:
    export ANTHROPIC_API_KEY=sk-ant-...
    ./.venv/bin/python -m tools.llm_demo scenarios/combined_attack.json
"""
from __future__ import annotations

import os
import sys

import run_demo
from agents.llm_analysis_agent import LLMAnalystAgent


class _Ev:
    def __init__(self, d):
        self.t, self.event, self.kind = d["t"], d["event"], d["kind"]


def main(argv) -> int:
    scn = argv[1] if len(argv) > 1 else "scenarios/combined_attack.json"
    r = run_demo.run(scn, results_dir="results", verbose=False)
    events = [_Ev(d) for d in r["attack_events"]]

    # Ask for the key HERE (report time), not up front. Auto-skip for non-interactive runs.
    if not os.environ.get("ANTHROPIC_API_KEY") and sys.stdin.isatty():
        import getpass
        try:
            key = getpass.getpass("Paste ANTHROPIC_API_KEY for the real Claude report (or Enter to skip): ").strip()
        except (EOFError, KeyboardInterrupt):
            key = ""
        if key:
            os.environ["ANTHROPIC_API_KEY"] = key

    res = LLMAnalystAgent(prefer_llm=True).analyze(
        scenario={"scenario_id": r["metrics"]["scenario_id"]},
        timeline=r["timeline"], actions=r["actions"], attack_events=events)

    real = res.source != "deterministic_fallback"
    bar = "=" * 68
    print(bar)
    if real:
        print(f"  SOURCE: {res.source}   *** REAL LLM (Claude) ***")
    else:
        print("  SOURCE: deterministic_fallback   *** NOT a real LLM ***")
        print("  (no ANTHROPIC_API_KEY resolved -> safety-net rules ran, not Claude)")
    print(bar)
    print(f"scenario           : {r['metrics']['scenario_id']}")
    print(f"severity           : {res.severity}")
    print(f"MITRE ATT&CK/ATLAS : {', '.join(res.mitre_attack_ids)}")
    print(f"confidence         : {res.confidence}")
    print(f"human_review_req   : {res.human_review_required}")
    print(f"advisory_only      : {res.advisory_only}  (never executes -- policy engine decides)")
    print(f"guard_flagged      : {res.guard_flagged}  (F4 prompt-injection screen)")
    print("-" * 68)
    print("campaign_summary:\n  " + res.campaign_summary)
    print("recommended_actions (ADVISORY):\n  " + ", ".join(res.recommended_actions))
    print("rationale:\n  " + res.rationale)
    print(bar)
    if not real:
        print("To see the REAL LLM here:  export ANTHROPIC_API_KEY=sk-ant-...  then rerun.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
