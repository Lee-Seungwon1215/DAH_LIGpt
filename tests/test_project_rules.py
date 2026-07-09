"""Safety guardrail test (Ticket 0, updated for F3 human-on-the-loop).

Scans the SYSTEM IMPLEMENTATION (source code + policy YAML) for forbidden strings
that would indicate either (a) a runtime BLOCKING wait on a human, or (b) a real
(non-mock) attack / destructive operation.

DESIGN NOTE -- why the list changed:
  The original rule forbade *any* human-approval token to enforce "런타임 사람 개입 0회".
  The F3 change adopts a REVERSIBILITY-BASED authority split (DoD 'Governable'
  principle; reversible actions auto, irreversible/high-risk actions gated for
  async operator approval). Crucially this is *non-blocking*: the system never
  calls input() or waits -- a gated high-risk action is logged PENDING_HUMAN_APPROVAL
  and the vehicle is made-safe with a reversible HOLD while it keeps running fully
  autonomously. So the genuine invariants we still enforce are:
    * NO runtime blocking on a human  (input(, wait_for_operator)
    * NO real RF/GPS/destructive ops  (gps-sdr-sim, hackrf_transfer, uhd_tx, rm ...)
  The async status labels PENDING_HUMAN_APPROVAL / requires_approval are now allowed
  and are POSITIVELY asserted by test_high_risk_actions_are_gated below.

Scope: scan source packages + policy config + run_demo.py; exclude docs/, tests/,
.venv/, __pycache__/, results/, scenarios/ (JSON data).
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Directories whose .py / .yaml / .yml files ARE the deployed system -> must be clean.
SCAN_DIRS = [
    "simulator",
    "scoring",
    "agents",
    "utils",
    "adapters",
    "policy",
]

# Extra top-level files that are part of the runnable system.
SCAN_FILES = [
    "run_demo.py",
]

SCAN_SUFFIXES = {".py", ".yaml", ".yml"}

# Forbidden = runtime BLOCKING on a human, or real RF/GPS/destructive operations.
# (Async human-on-the-loop status labels are intentionally NOT here -- see docstring
#  and test_high_risk_actions_are_gated.)
FORBIDDEN_PATTERNS = [
    "input(",                 # would block the autonomous loop on stdin
    "wait_for_operator",      # would block waiting for a human
    "os.system('rm",
    "subprocess.call(['rm",
    "gps-sdr-sim",            # real GNSS signal generation
    "hackrf_transfer",        # real RF transmission
    "uhd_tx",                 # real RF transmission
]


def _iter_scanned_files():
    for d in SCAN_DIRS:
        base = PROJECT_ROOT / d
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if "__pycache__" in path.parts:
                continue
            if path.suffix in SCAN_SUFFIXES and path.is_file():
                yield path
    for f in SCAN_FILES:
        path = PROJECT_ROOT / f
        if path.exists() and path.suffix in SCAN_SUFFIXES:
            yield path


def test_no_forbidden_strings_in_source_and_yaml():
    violations = []
    scanned = 0
    for path in _iter_scanned_files():
        scanned += 1
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in FORBIDDEN_PATTERNS:
            if pattern in text:
                rel = path.relative_to(PROJECT_ROOT)
                violations.append(f"{rel}: forbidden pattern {pattern!r}")
    assert scanned > 0, "No source/YAML files were scanned -- check SCAN_DIRS."
    assert not violations, "Forbidden strings found:\n" + "\n".join(violations)


def test_results_directory_exists():
    # run_demo.py writes artifacts here; keep it present in the repo.
    assert (PROJECT_ROOT / "results").is_dir()


def test_safety_and_spec_docs_exist():
    assert (PROJECT_ROOT / "docs" / "SAFETY.md").is_file()
    assert (PROJECT_ROOT / "docs" / "SPEC.md").is_file()


def test_high_risk_actions_are_gated(tmp_path):
    """F3 safety invariant: no high-risk/irreversible action ever auto-executes.

    In a scenario that drives the policy to propose safe_return (a high-risk action),
    it MUST be gated for operator approval (human-on-the-loop) and made-safe with a
    reversible HOLD -- never auto-executed unilaterally.
    """
    import run_demo
    result = run_demo.run("scenarios/critical_no_recovery.json", results_dir=tmp_path, verbose=False)
    m = result["metrics"]
    # the invariant: high-risk actions never slip through as AUTO_POLICY
    assert m["high_risk_auto_executed_without_approval"] == 0
    # and the gate actually engaged (the scenario is built to trigger it)
    assert m["high_risk_actions_gated"] >= 1
    # safe_return may appear as a GATED record (executed=False) but must never EXECUTE
    assert "safe_return" not in [a["action"] for a in result["actions"] if a.get("executed", True)]
