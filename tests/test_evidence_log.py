"""Ticket 5 -- evidence logger / hash chain tests."""
from __future__ import annotations

import json

import pytest

from utils.evidence_logger import EvidenceIntegrityError, EvidenceLogger, verify_log_chain


def _record(t, action, state_before, state_after):
    return {
        "scenario_id": "combined_attack_demo_01",
        "t": t,
        "agent": "DefenseAgent",
        "state_before": state_before,
        "state_after": state_after,
        "scores": {"pnt_trust": 62.1, "c2_resilience": 58.0, "route_integrity": 35.0},
        "trigger": "mission_hash_mismatch",
        "action": action,
        "policy_rule": "ROUTE_INTEGRITY_CRITICAL",
        "authorization": "AUTO_POLICY",
        "human_intervention": False,
        "evidence_count": 3,
        "reason": "test record",
        "source_tick_hash": "sha256:deadbeef",
    }


def test_append_assigns_ids_and_chain(tmp_path):
    logger = EvidenceLogger(tmp_path / "evidence_log.jsonl")
    r1 = logger.append(_record(65.0, "reject_mission_update", "CONSTRAINED", "RECOVERY"))
    r2 = logger.append(_record(66.0, "restore_verified_plan", "RECOVERY", "RECOVERY"))
    assert r1["event_id"].startswith("evt_000065_")
    assert r1["previous_event_hash"].startswith("sha256:")
    # chain links: r2.previous == r1.event
    assert r2["previous_event_hash"] == r1["event_hash"]
    assert r1["event_hash"] != r2["event_hash"]


def test_verify_log_chain_ok(tmp_path):
    path = tmp_path / "evidence_log.jsonl"
    logger = EvidenceLogger(path)
    for i in range(5):
        logger.append(_record(60.0 + i, "collect_more_logs", "NORMAL", "CAUTION"))
    assert verify_log_chain(path) is True


def test_verify_log_chain_detects_tamper(tmp_path):
    path = tmp_path / "evidence_log.jsonl"
    logger = EvidenceLogger(path)
    logger.append(_record(1.0, "collect_more_logs", "NORMAL", "CAUTION"))
    logger.append(_record(2.0, "hold_ugv", "CAUTION", "CONSTRAINED"))
    # tamper with the first record's payload on disk
    lines = path.read_text().splitlines()
    rec0 = json.loads(lines[0])
    rec0["action"] = "resume_ugv"  # change without recomputing hash
    lines[0] = json.dumps(rec0, ensure_ascii=False)
    path.write_text("\n".join(lines) + "\n")
    assert verify_log_chain(path) is False


def test_rejects_human_intervention_true(tmp_path):
    logger = EvidenceLogger(tmp_path / "evidence_log.jsonl")
    rec = _record(1.0, "hold_ugv", "NORMAL", "CAUTION")
    rec["human_intervention"] = True
    with pytest.raises(EvidenceIntegrityError):
        logger.append(rec)


def test_rejects_non_auto_policy_authorization(tmp_path):
    logger = EvidenceLogger(tmp_path / "evidence_log.jsonl")
    rec = _record(1.0, "hold_ugv", "NORMAL", "CAUTION")
    rec["authorization"] = "MANUAL_OPERATOR"
    with pytest.raises(EvidenceIntegrityError):
        logger.append(rec)
