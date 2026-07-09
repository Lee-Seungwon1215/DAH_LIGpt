"""DEEP RL red -- a Q-network (DQN) trained over the CONTINUOUS blue trust-score state.

Upgrades the tabular Q-learning red (ml/rl_red.py) to a neural policy: instead of a
5-bit "who's detecting me" state, the network sees the ACTUAL trust scores (7-dim
continuous), so it can condition its attack on HOW degraded each channel is. Trained
with experience replay + a target network (standard DQN), real backprop (ml/qnet.py).

Train + evaluate (learning curve; deep-vs-random-vs-tabular):
    ./.venv/bin/python -m ml.rl_red_deep
Saves the learned Q-network to ml/models/red_dqn.json (driven by DeepQRedPolicy).
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

from ml.qnet import QNet
from ml.rl_red import (EPISODE_LEN, N_ACTIONS, STATE_KEYS, RedEnv, _decode,
                       _greedy_return, _random_return, state_vec)

MODELS = Path(__file__).resolve().parent / "models"
R_SCALE = 0.02          # scale rewards so TD targets stay small -> stable MLP training


def train(episodes=1200, hidden=32, gamma=0.9, lr=1e-3, batch=64, buf=6000,
          target_sync=10, eps0=0.5, seed=0):
    rng = np.random.default_rng(seed)
    env = RedEnv()
    q = QNet([len(STATE_KEYS), hidden, N_ACTIONS], seed=seed, lr=lr)
    tgt = QNet([len(STATE_KEYS), hidden, N_ACTIONS], seed=seed, lr=lr)
    tgt.copy_from(q)
    replay: deque = deque(maxlen=buf)
    curve = []
    for ep in range(episodes):
        eps = max(0.05, eps0 * (1 - ep / episodes))
        env.reset()
        s = state_vec(env.last_scores)
        total = 0.0
        for _ in range(EPISODE_LEN):
            a = int(rng.integers(N_ACTIONS)) if rng.random() < eps else int(q.q(s)[0].argmax())
            _, r, done = env.step(a)
            s2 = state_vec(env.last_scores)
            replay.append((s, a, r * R_SCALE, s2, done))
            total += r
            s = s2
            if len(replay) >= batch:
                idx = rng.integers(len(replay), size=batch)
                S = np.array([replay[i][0] for i in idx])
                A = np.array([replay[i][1] for i in idx])
                R = np.array([replay[i][2] for i in idx])
                S2 = np.array([replay[i][3] for i in idx])
                D = np.array([replay[i][4] for i in idx], dtype=float)
                targets = R + gamma * tgt.q(S2).max(axis=1) * (1.0 - D)
                q.train_batch(S, A, targets)
            if done:
                break
        if ep % target_sync == 0:
            tgt.copy_from(q)
        curve.append(total)
    return q, curve, env


def _greedy_return_net(env, q) -> float:
    env.reset()
    s = state_vec(env.last_scores)
    tot = 0.0
    for _ in range(EPISODE_LEN):
        a = int(q.q(s)[0].argmax())
        _, r, done = env.step(a)
        s = state_vec(env.last_scores)
        tot += r
        if done:
            break
    return tot


class DeepQRedPolicy:
    """The LEARNED deep-RL red policy (greedy over the Q-network) for the demo."""

    def __init__(self, q: QNet):
        self.q = q
        self.active: dict[str, float] = {}

    @classmethod
    def load(cls, path):
        return cls(QNet.load(path))

    def act(self, scores: dict):
        a = int(self.q.q(state_vec(scores))[0].argmax())
        ch, inten = _decode(a)
        self.active[ch] = inten
        return ch, inten


def main() -> int:
    print("[1/3] training DEEP RL red (DQN over continuous state) ...")
    q, curve, env = train(episodes=1200)
    seg = len(curve) // 6
    means = [round(sum(curve[i * seg:(i + 1) * seg]) / seg, 1) for i in range(6)]
    print(f"      episode-return by phase (should RISE): {means}   params={q.summary()['n_parameters']}")

    print("[2/3] deep vs random (and vs tabular if present) ...")
    deep = _greedy_return_net(env, q)          # env+greedy are deterministic -> one run is exact
    rand = sum(_random_return(env, s) for s in range(5)) / 5   # random IS stochastic -> average
    line = f"      deep greedy={deep:.0f}   random={rand:.0f}"
    tab_card = MODELS / "red_q_card.json"
    if tab_card.exists():
        tab = json.loads(tab_card.read_text()).get("learned_return")
        line += f"   tabular={tab:.0f}"
    print(line + f"   => {'DEEP beats random' if deep > rand else 'no improvement'}")

    print("[3/3] saving deep policy ...")
    MODELS.mkdir(parents=True, exist_ok=True)
    q.save(MODELS / "red_dqn.json")
    (MODELS / "red_dqn_card.json").write_text(json.dumps({
        "type": "dqn_red (deep Q-network, experience replay + target net)",
        "state": f"continuous {len(STATE_KEYS)}-dim trust scores {STATE_KEYS}",
        "actions": N_ACTIONS, "model": q.summary(),
        "training_return_by_phase": means, "deep_return": round(deep, 1),
        "random_return": round(rand, 1),
    }, indent=2), encoding="utf-8")
    print("      wrote ml/models/red_dqn.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
