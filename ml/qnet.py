"""A small from-scratch neural network for deep RL (Q-network), numpy only.

Feed-forward MLP: continuous state -> Q-value per action. Forward pass, backprop, and
Adam are implemented explicitly (same machinery as ml/autoencoder.py, no torch). Trains
on TD targets for the taken action (Q-learning loss). Used by ml/rl_red_deep.py to make
the RED agent a DEEP reinforcement learner over the *continuous* blue trust-score state.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class QNet:
    def __init__(self, dims: list[int], *, seed: int = 0, lr: float = 1e-3):
        self.dims = list(dims)
        self.lr = lr
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(2.0 / dims[i]), (dims[i], dims[i + 1]))
                  for i in range(len(dims) - 1)]
        self.b = [np.zeros(dims[i + 1]) for i in range(len(dims) - 1)]
        self._mW = [np.zeros_like(w) for w in self.W]
        self._vW = [np.zeros_like(w) for w in self.W]
        self._mb = [np.zeros_like(b) for b in self.b]
        self._vb = [np.zeros_like(b) for b in self.b]
        self._t = 0

    def _forward(self, X):
        a, caches = X, []
        n = len(self.W)
        for i in range(n):
            z = a @ self.W[i] + self.b[i]
            caches.append((a, z))
            a = np.maximum(0.0, z) if i < n - 1 else z     # ReLU hidden, linear output
        return a, caches

    def q(self, X):
        return self._forward(np.atleast_2d(np.asarray(X, dtype=float)))[0]

    def train_batch(self, X, A, targets) -> float:
        X = np.asarray(X, dtype=float)
        A = np.asarray(A, dtype=int)
        targets = np.asarray(targets, dtype=float)
        Q, caches = self._forward(X)
        m = X.shape[0]
        chosen = Q[np.arange(m), A]
        loss = float(((chosen - targets) ** 2).mean())
        dQ = np.zeros_like(Q)
        dQ[np.arange(m), A] = (2.0 / m) * (chosen - targets)   # gradient only on taken action
        n = len(self.W)
        dA = dQ
        gW = [None] * n
        gb = [None] * n
        for i in reversed(range(n)):
            a_prev, z = caches[i]
            dZ = dA if i == n - 1 else dA * (z > 0)
            gW[i] = a_prev.T @ dZ
            gb[i] = dZ.sum(axis=0)
            dA = dZ @ self.W[i].T
        self._adam(gW, gb)
        return loss

    def _adam(self, gW, gb, b1=0.9, b2=0.999, eps=1e-8):
        self._t += 1
        for i in range(len(self.W)):
            for m_, v_, g, p in ((self._mW, self._vW, gW[i], self.W),
                                 (self._mb, self._vb, gb[i], self.b)):
                m_[i] = b1 * m_[i] + (1 - b1) * g
                v_[i] = b2 * v_[i] + (1 - b2) * (g * g)
                mh = m_[i] / (1 - b1 ** self._t)
                vh = v_[i] / (1 - b2 ** self._t)
                p[i] -= self.lr * mh / (np.sqrt(vh) + eps)

    def copy_from(self, other: "QNet") -> None:
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]

    def save(self, path) -> None:
        Path(path).write_text(json.dumps({
            "dims": self.dims, "lr": self.lr,
            "W": [w.tolist() for w in self.W], "b": [b.tolist() for b in self.b],
        }), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "QNet":
        o = json.loads(Path(path).read_text())
        net = cls(o["dims"], lr=o["lr"])
        net.W = [np.array(w) for w in o["W"]]
        net.b = [np.array(b) for b in o["b"]]
        return net

    def summary(self) -> dict:
        return {"type": "mlp_q_network", "dims": self.dims,
                "n_parameters": sum(w.size for w in self.W) + sum(b.size for b in self.b),
                "activation": "relu_hidden_linear_output"}
