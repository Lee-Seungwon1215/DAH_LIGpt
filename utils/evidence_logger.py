"""Ticket 5 -- append-only, hash-chained evidence logger.

Every record is stamped with an ``event_id``, a ``previous_event_hash`` and its own
``event_hash`` (sha256 over the canonical record without ``event_hash``), forming a
tamper-evident chain. The logger ENFORCES the runtime-autonomy invariant: every
evidence record must carry ``human_intervention == False`` (nothing BLOCKS on a human
at runtime -- the loop always makes-safe autonomously). ``authorization`` must be one
of the allowed values: ``AUTO_POLICY`` for an executed action, or
``PENDING_HUMAN_APPROVAL`` for a high-risk action the F3 gate held for async operator
approval (still non-blocking; a reversible HOLD ran meanwhile).
"""
from __future__ import annotations

import json
from pathlib import Path

from utils.hashing import GENESIS_HASH, canonical_json, sha256_dict

# Fields the guide requires on an evidence record (section 8.2).
REQUIRED_FIELDS = (
    "scenario_id",
    "t",
    "agent",
    "state_before",
    "state_after",
    "scores",
    "trigger",
    "action",
    "policy_rule",
    "authorization",
    "human_intervention",
    "evidence_count",
    "reason",
    "source_tick_hash",
)


class EvidenceIntegrityError(ValueError):
    pass


# Authorizations allowed in the evidence chain. AUTO_POLICY = executed autonomously;
# PENDING_HUMAN_APPROVAL = high-risk action gated for async operator approval (F3).
ALLOWED_AUTHORIZATIONS = ("AUTO_POLICY", "PENDING_HUMAN_APPROVAL")


def manifest_path(path: str | Path) -> Path:
    """Sidecar holding {count, final_hash} -- lets the verifier detect TAIL-TRUNCATION
    and whole-file rewrite, which a pure internal-link check cannot. (Honest limit: the
    manifest must itself be protected out-of-band; full tamper-evidence needs an external
    anchor. This closes the two most obvious tampers, not a manifest-aware adversary.)"""
    return Path(str(path) + ".manifest.json")


class EvidenceLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._prev_hash = GENESIS_HASH
        self._t_index: dict[int, int] = {}
        self.records: list[dict] = []
        # truncate any previous run
        self.path.write_text("", encoding="utf-8")
        self._write_manifest()

    def _write_manifest(self) -> None:
        manifest_path(self.path).write_text(
            json.dumps({"count": len(self.records), "final_hash": self._prev_hash}),
            encoding="utf-8")

    def _next_event_id(self, t: float) -> str:
        ti = int(t)
        self._t_index[ti] = self._t_index.get(ti, 0) + 1
        return f"evt_{ti:06d}_{self._t_index[ti]:03d}"

    def append(self, record: dict) -> dict:
        rec = dict(record)
        # enforce autonomy invariant
        rec.setdefault("authorization", "AUTO_POLICY")
        rec.setdefault("human_intervention", False)
        if rec["human_intervention"] is not False:
            raise EvidenceIntegrityError("human_intervention must be False (no runtime human in the loop)")
        if rec["authorization"] not in ALLOWED_AUTHORIZATIONS:
            raise EvidenceIntegrityError(
                f"authorization must be one of {ALLOWED_AUTHORIZATIONS}")
        # fill required fields with safe defaults
        for key in REQUIRED_FIELDS:
            rec.setdefault(key, None)
        # chain metadata
        rec["event_id"] = self._next_event_id(rec.get("t") or 0)
        rec["previous_event_hash"] = self._prev_hash
        rec.pop("event_hash", None)
        event_hash = sha256_dict(rec)
        rec["event_hash"] = event_hash
        self._prev_hash = event_hash

        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.records.append(rec)
        self._write_manifest()
        return rec

    def __len__(self) -> int:
        return len(self.records)


def verify_log_chain(path: str | Path) -> bool:
    """Recompute the chain and confirm every event_hash + link is intact.

    Also cross-checks the manifest sidecar (if present) so TAIL-TRUNCATION (dropping the
    last N records) and whole-file rewrite-from-genesis are caught -- a pure internal-link
    walk passes both of those. Without a manifest it falls back to link-only checking.
    """
    p = Path(path)
    if not p.exists():
        return False
    prev = GENESIS_HASH
    count = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        stored = rec.get("event_hash")
        if rec.get("previous_event_hash") != prev:
            return False
        recomputed = sha256_dict({k: v for k, v in rec.items() if k != "event_hash"})
        if recomputed != stored:
            return False
        prev = stored
        count += 1

    mp = manifest_path(p)
    if mp.exists():
        try:
            man = json.loads(mp.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return False
        if int(man.get("count", -1)) != count:      # tail-truncation / insertion
            return False
        if man.get("final_hash") != prev:           # truncation / rewrite-from-genesis
            return False
    return True
