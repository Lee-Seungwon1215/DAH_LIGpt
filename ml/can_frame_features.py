"""Frame-level CAN feature extraction for the can-train-and-test dataset.

can-train-and-test (Lampe & Meng, Computers & Security 2024) is a public, multi-vehicle
CAN intrusion benchmark at the FRAME level: ``timestamp, arbitration_id, data_field,
attack``. This is a DIFFERENT feature space than SynCAN's signal-level rows -- using it
shows the same real autoencoder generalises across datasets, not just one benchmark.

Each non-overlapping window of ``window`` frames -> a 6-dim feature vector:
    [msg_rate_hz, unique_id_count, id_entropy, mean_iat_ms, std_iat_ms, mean_data_byte]
A window is labelled attack=1 if it contains any attack frame. A DoS flood (one ID
injected at high rate) collapses id_entropy / unique_id_count and spikes msg_rate --
exactly the distribution shift an autoencoder trained on normal windows will flag.
"""
from __future__ import annotations

import math

import numpy as np


def _mean_byte(hexstr: str) -> float:
    """Mean of the data bytes (0..255 -> 0..1); robust to odd/empty fields."""
    if not hexstr:
        return 0.0
    vals = []
    for i in range(0, len(hexstr) - 1, 2):
        try:
            vals.append(int(hexstr[i:i + 2], 16))
        except ValueError:
            pass
    return (sum(vals) / len(vals) / 255.0) if vals else 0.0


def _window_features(ts, ids, dbytes) -> list[float]:
    span = max(1e-6, ts[-1] - ts[0])
    iats = np.diff(ts) if len(ts) > 1 else np.array([0.0])
    counts: dict[str, int] = {}
    for a in ids:
        counts[a] = counts.get(a, 0) + 1
    n = len(ids)
    entropy = -sum((c / n) * math.log((c / n) + 1e-12) for c in counts.values())
    return [
        len(ts) / span,                       # msg_rate_hz
        float(len(counts)),                   # unique_id_count
        entropy,                              # id_entropy
        float(iats.mean() * 1000.0),          # mean_iat_ms
        float(iats.std() * 1000.0),           # std_iat_ms
        float(np.mean(dbytes)),               # mean_data_byte (normalised)
    ]


def load_can_frames(path: str, *, window: int = 100, max_windows: int | None = None):
    """Stream a can-train-and-test CSV into (X, y): X = per-window features, y = attack?"""
    Xs: list = []
    ys: list = []
    bt: list = []
    bid: list = []
    bdb: list = []
    blab = 0
    with open(path, encoding="utf-8") as f:
        f.readline()  # header
        for line in f:
            p = line.rstrip("\n").split(",")
            if len(p) < 4:
                continue
            try:
                bt.append(float(p[0]))
                bid.append(p[1])
                bdb.append(_mean_byte(p[2]))
                blab |= int(p[3])
            except ValueError:
                continue
            if len(bt) >= window:
                Xs.append(_window_features(bt, bid, bdb))
                ys.append(blab)
                bt, bid, bdb, blab = [], [], [], 0
                if max_windows and len(Xs) >= max_windows:
                    break
    return np.asarray(Xs, dtype=float), np.asarray(ys, dtype=int)
