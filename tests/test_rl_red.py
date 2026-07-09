"""Trained RL red-team agent tests (fast) + the committed learned-policy artifact."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("numpy")

from ml.rl_red import N_ACTIONS, QRedPolicy, RedEnv, _decode, q_learn  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
QMODEL = ROOT / "ml" / "models" / "red_q.json"
QCARD = ROOT / "ml" / "models" / "red_q_card.json"


def test_env_step_returns_valid_transition():
    env = RedEnv()
    s = env.reset()
    assert 0 <= s < 32
    s2, r, done = env.step(0)
    assert 0 <= s2 < 32 and isinstance(r, float) and isinstance(done, bool)


def test_action_decode():
    ch, inten = _decode(0)
    assert ch == "pnt" and 0.0 < inten <= 1.0
    assert len({_decode(a)[0] for a in range(N_ACTIONS)}) == 5


def test_short_training_produces_learning_signal():
    # a short run must at least train without error and produce a non-trivial Q-table
    Q, curve, env = q_learn(episodes=120, seed=0)
    assert len(curve) == 120
    assert float((Q != 0).sum()) > 0                      # something was learned


def test_committed_policy_beats_random_live():
    """LIVE eval (NOT a card read): load the SHIPPED Q-table, roll it out greedily against
    the real env, and require it to actually beat random. A card-JSON comparison would just
    re-read numbers written at train time; this re-runs the saved policy."""
    if not QMODEL.exists():
        pytest.skip("run: python -m ml.rl_red")
    from ml.rl_red import RedEnv, _greedy_return, _random_return
    Q = json.loads(QMODEL.read_text())
    env = RedEnv()
    learned = _greedy_return(env, Q)
    rand = sum(_random_return(env, s) for s in range(3)) / 3
    assert learned > rand      # the committed policy genuinely outperforms random, live


def test_qredpolicy_loads_and_acts():
    if not QMODEL.exists():
        pytest.skip("run: python -m ml.rl_red")
    pol = QRedPolicy.load(QMODEL)
    ch, inten = pol.act({"pnt_trust": 100, "c2_resilience": 100, "bus_integrity": 100,
                         "link_security": 100, "sensor_consistency": 100})
    assert ch in ("pnt", "c2", "can", "link", "sensor") and 0.0 < inten <= 1.0


# ------------------------------------------------------------- deep RL (DQN)
DQN_MODEL = ROOT / "ml" / "models" / "red_dqn.json"
DQN_CARD = ROOT / "ml" / "models" / "red_dqn_card.json"


def test_qnet_trains_toward_targets():
    """The Q-network's loss must fall when regressing to fixed targets (real backprop)."""
    import numpy as np
    from ml.qnet import QNet
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (64, 7))
    A = rng.integers(15, size=64)
    tgt = rng.normal(0, 1, 64)
    net = QNet([7, 16, 15], seed=0, lr=5e-3)
    first = net.train_batch(X, A, tgt)
    for _ in range(200):
        last = net.train_batch(X, A, tgt)
    assert last < first


def test_deep_training_runs():
    from ml.rl_red_deep import train
    q, curve, _ = train(episodes=40, seed=0)
    assert len(curve) == 40 and q.summary()["n_parameters"] > 0


def test_committed_deep_policy_beats_random_live():
    """LIVE eval of the SHIPPED DQN (load weights -> greedy rollout vs random), not a card read."""
    if not DQN_MODEL.exists():
        pytest.skip("run: python -m ml.rl_red_deep")
    from ml.qnet import QNet
    from ml.rl_red import RedEnv, _random_return
    from ml.rl_red_deep import _greedy_return_net
    q = QNet.load(DQN_MODEL)
    env = RedEnv()
    deep = _greedy_return_net(env, q)
    rand = sum(_random_return(env, s) for s in range(3)) / 3
    assert deep > rand


def test_deep_policy_loads_and_acts():
    if not DQN_MODEL.exists():
        pytest.skip("run: python -m ml.rl_red_deep")
    from ml.rl_red_deep import DeepQRedPolicy
    pol = DeepQRedPolicy.load(DQN_MODEL)
    ch, inten = pol.act({k: 100.0 for k in
                         ("pnt_trust", "c2_resilience", "route_integrity", "sensor_consistency",
                          "bus_integrity", "link_security", "swarm_integrity")})
    assert ch in ("pnt", "c2", "can", "link", "sensor")
