"""Ticket 5 -- canonical JSON + sha256 helpers for the evidence hash chain."""
from __future__ import annotations

import hashlib
import json

GENESIS_HASH = "sha256:" + "0" * 64


def canonical_json(obj) -> str:
    """Deterministic JSON encoding used for hashing (sorted keys, no whitespace)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_dict(obj) -> str:
    """Return 'sha256:<hex>' over the canonical JSON of obj."""
    return "sha256:" + sha256_hex(canonical_json(obj))
