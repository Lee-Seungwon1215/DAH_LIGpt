"""SynCAN feature extraction for unsupervised CAN intrusion detection.

SynCAN (Hanselmann et al., "CANet", IEEE Access 2020) is a public benchmark for
UNSUPERVISED CAN-bus IDS: train on normal traffic, detect anomalies. Rows are
signal-level: ``Label, Time, ID, Signal1..4_of_ID`` with 10 IDs carrying
(2,3,2,1,2,2,2,1,1,4) = 20 signals total.

Feature vector = the current 20-dim **signal snapshot**: as each message arrives we
overwrite that ID's signal slots, then (every ``emit_every`` messages) emit the full
20-dim state. A spoofed/plateaued/flooded signal makes the snapshot deviate from the
learned normal manifold, which the autoencoder flags via reconstruction error. This is
the standard SynCAN setup and needs no labels for training (labels are used only to
score detection on the attack test sets).
"""
from __future__ import annotations

import numpy as np

# signal count per ID (from the SynCAN README)
SIG_COUNTS = {"id1": 2, "id2": 3, "id3": 2, "id4": 1, "id5": 2,
              "id6": 2, "id7": 2, "id8": 1, "id9": 1, "id10": 4}
# cumulative offset of each ID's first signal in the 20-dim vector
_OFFSETS: dict[str, int] = {}
_o = 0
for _id in ("id1", "id2", "id3", "id4", "id5", "id6", "id7", "id8", "id9", "id10"):
    _OFFSETS[_id] = _o
    _o += SIG_COUNTS[_id]
N_FEATURES = _o  # 20


def load_syncan(path: str, *, emit_every: int = 10, max_snapshots: int | None = None,
                with_timing: bool = True):
    """Stream a SynCAN CSV into (X, y): X = signal snapshot (+ timing), y = per-snapshot label.

    ``with_timing`` appends a per-ID inter-arrival time (IAT) feature so the model also
    sees *timing* anomalies (flooding / suppression), not just signal-value anomalies --
    a signal-only snapshot is blind to pure timing attacks. ``emit_every`` downsamples;
    the running state is still updated on every message so each snapshot is current.
    """
    snap = np.zeros(N_FEATURES, dtype=float)
    last_t = {cid: None for cid in SIG_COUNTS}   # last timestamp seen per ID (for IAT)
    cur_iat = 0.0
    Xs: list = []
    ys: list = []
    with open(path, encoding="utf-8") as f:
        f.readline()  # header
        for i, line in enumerate(f):
            parts = line.rstrip("\n").split(",")
            if len(parts) < 4:
                continue
            try:
                label = int(parts[0])
                t = float(parts[1])
                cid = parts[2]
                off = _OFFSETS.get(cid)
                if off is None:
                    continue
                n = SIG_COUNTS[cid]
                for j in range(n):
                    v = parts[3 + j]
                    if v != "":
                        snap[off + j] = float(v)
                if last_t[cid] is not None:
                    cur_iat = max(0.0, min(1000.0, t - last_t[cid]))  # ms, clamped
                last_t[cid] = t
            except (ValueError, IndexError):
                continue
            if i % emit_every == 0:
                row = np.append(snap, cur_iat) if with_timing else snap.copy()
                Xs.append(row.copy())
                ys.append(label)
                if max_snapshots and len(Xs) >= max_snapshots:
                    break
    return np.asarray(Xs), np.asarray(ys, dtype=int)


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUC via the rank (Mann-Whitney U) statistic; robust and dependency-free.

    Uses MIDRANKS for ties (averaged ranks), so tied scores contribute 0.5 as they
    should. (Plain argsort ranks would give tied groups arbitrary distinct ranks and
    can drive the AUC far from 0.5 on tie-heavy inputs.)
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    n = len(scores)
    sorted_ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:                                   # assign each tied group its average rank
        j = i
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        sorted_ranks[i:j] = (i + 1 + j) / 2.0      # mean of ranks (i+1 .. j), 1-indexed
        i = j
    ranks = np.empty(n, dtype=float)
    ranks[order] = sorted_ranks
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
