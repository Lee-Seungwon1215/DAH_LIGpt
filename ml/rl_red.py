"""A trained RED agent -- tabular Q-learning that learns to attack the blue defender.

Genuinely *trained* (unlike the hand-coded AdaptiveRedAgent): the policy is learned from
reward over many episodes against the running blue pipeline (observer rule scores + the
loaded NN + CUSUM + deterministic policy).

  state  : per-channel "is blue's rule score degraded" flag (5 bits -> 32 states).
           NOTE (honest limitation): this abstraction is deliberately coarse -- it does
           NOT encode the current attack intensities (`active`), so within an episode the
           tabular MDP is only approximately Markov and the greedy policy mostly learns a
           channel *ordering*. The deep variant (ml/rl_red_deep.py) removes this by
           conditioning on the continuous trust scores -- which is why it scores higher.
  action : (channel, intensity) -> 5 channels x 3 intensities = 15 actions; the chosen
           channel's attack is set to that intensity and PERSISTS (a running campaign).
  reward : (absolute) mission_risk this tick  -  penalty per NEW *rule-IDS* trigger. The
           episode return is thus the area under the risk curve minus detection penalties;
           the agent learns to raise/hold risk while avoiding RULE detections. (The
           NN/CUSUM run during training but shape reward only INDIRECTLY -- via whatever
           the deterministic policy does when they fire; the reward term keys off
           o.triggers, i.e. the rule IDS.)

Train + evaluate (learning curve, learned-vs-random):  ./.venv/bin/python -m ml.rl_red
The learned Q-table is saved to ml/models/red_q.json and driven by QRedPolicy (greedy).
"""
from __future__ import annotations

import json
from pathlib import Path

from agents.adaptive_red_agent import apply_channel
from agents.defense_agent import DefenseAgent, PolicyEngine
from agents.observer_agent import ObserverAgent
from scoring.anomaly_detector import ResidualAnomalyDetector
from simulator.mission_simulator import MissionSimulator

CHANNELS = ["pnt", "c2", "can", "link", "sensor"]
INTENSITIES = [0.4, 0.7, 1.0]
N_ACTIONS = len(CHANNELS) * len(INTENSITIES)          # 15
SCORE_KEY = {"pnt": "pnt_trust", "c2": "c2_resilience", "can": "bus_integrity",
             "link": "link_security", "sensor": "sensor_consistency"}
EPISODE_LEN = 40
DETECT_PENALTY = 25.0

MODELS = Path(__file__).resolve().parent / "models"


def _decode(a: int):
    return CHANNELS[a // len(INTENSITIES)], INTENSITIES[a % len(INTENSITIES)]


def _state(scores: dict) -> int:
    s = 0
    for i, ch in enumerate(CHANNELS):
        if scores.get(SCORE_KEY[ch], 100.0) < 85.0:
            s |= (1 << i)
    return s


# continuous state for deep RL: the actual trust scores (normalised to ~[0,1])
STATE_KEYS = ["pnt_trust", "c2_resilience", "route_integrity", "sensor_consistency",
              "bus_integrity", "link_security", "swarm_integrity"]


def state_vec(scores: dict) -> list:
    return [scores.get(k, 100.0) / 100.0 for k in STATE_KEYS]


class RedEnv:
    """Sim + blue defender as an RL environment for the red attacker."""

    def __init__(self, scenario_path="scenarios/normal.json"):
        self.sim = MissionSimulator.from_file(scenario_path)
        self._nn = self._load_nn()

    @staticmethod
    def _load_nn():
        p = MODELS / "sim_ae.json"
        if not p.exists():
            return None
        try:
            from ml.sim_detector import SimNeuralDetector
            return SimNeuralDetector.load(p)
        except Exception as e:                      # a present-but-broken model must not be silent
            import sys
            print(f"[rl_red] WARNING: sim_ae.json present but failed to load ({e}); "
                  f"training WITHOUT the NN in the loop.", file=sys.stderr)
            return None

    def reset(self):
        self.obs = ObserverAgent()
        self.cusum = ResidualAnomalyDetector().fit(
            [self.sim.baseline_tick(round(i * self.sim.tick_s, 6)) for i in range(12)], self.sim.waypoints)
        self.defense = DefenseAgent(PolicyEngine(), tick_s=self.sim.tick_s)
        self.active: dict[str, float] = {}
        self.seen_triggers: set = set()
        self.i = 0
        self.prev = None
        self.last_scores = {k: 100.0 for k in STATE_KEYS}   # continuous state (deep RL)
        return 0  # all-healthy discrete state

    def step(self, action: int):
        ch, inten = _decode(action)
        self.active[ch] = inten                       # persistent running campaign
        t = round(self.i * self.sim.tick_s, 6)
        tick = self.sim.baseline_tick(t)
        for c, x in self.active.items():
            apply_channel(tick, c, x)
        o = self.obs.observe(tick, self.prev, self.sim.waypoints, detector=self.cusum)
        if self._nn is not None:
            nn = self._nn.update(tick)
            if nn.is_anomaly and not (o.ml_anomaly and o.ml_anomaly.get("is_anomaly")):
                o.ml_anomaly = nn.to_dict()
        self.defense.step(tick, o, is_last=(self.i == EPISODE_LEN - 1))

        new_trig = [x for x in o.triggers if x not in self.seen_triggers]
        self.seen_triggers.update(o.triggers)
        reward = float(o.scores["mission_risk"]) - DETECT_PENALTY * len(new_trig)

        self.last_scores = dict(o.scores)
        self.prev = tick
        self.i += 1
        return _state(o.scores), reward, self.i >= EPISODE_LEN


def q_learn(episodes=1500, alpha=0.4, gamma=0.9, eps0=0.4, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    env = RedEnv()
    Q = np.zeros((32, N_ACTIONS))
    curve = []
    for ep in range(episodes):
        eps = eps0 * (1 - ep / episodes)              # decay exploration
        s = env.reset()
        total = 0.0
        for _ in range(EPISODE_LEN):
            a = int(rng.integers(N_ACTIONS)) if rng.random() < eps else int(Q[s].argmax())
            s2, r, done = env.step(a)
            target = r if done else r + gamma * Q[s2].max()   # don't bootstrap past horizon
            Q[s, a] += alpha * (target - Q[s, a])
            s, total = s2, total + r
            if done:
                break
        curve.append(total)
    return Q, curve, env


def _greedy_return(env, Q):
    import numpy as np
    s = env.reset()
    tot = 0.0
    for _ in range(EPISODE_LEN):
        s, r, done = env.step(int(np.asarray(Q)[s].argmax()))
        tot += r
        if done:
            break
    return tot


def _random_return(env, seed=1):
    import numpy as np
    rng = np.random.default_rng(seed)
    s = env.reset()
    tot = 0.0
    for _ in range(EPISODE_LEN):
        s, r, done = env.step(int(rng.integers(N_ACTIONS)))
        tot += r
        if done:
            break
    return tot


class QRedPolicy:
    """The LEARNED red policy (greedy over the trained Q-table) for use in the demo."""

    def __init__(self, Q):
        self.Q = Q
        self.active: dict[str, float] = {}

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def act(self, scores: dict):
        s = _state(scores)
        a = int(max(range(N_ACTIONS), key=lambda i: self.Q[s][i]))
        ch, inten = _decode(a)
        self.active[ch] = inten
        return ch, inten


def main() -> int:
    print("[1/3] training RL red (Q-learning self-play vs blue) ...")
    Q, curve, env = q_learn(episodes=1500)
    seg = len(curve) // 5
    means = [round(sum(curve[i * seg:(i + 1) * seg]) / seg, 1) for i in range(5)]
    print(f"      episode-return by training phase (should RISE): {means}")
    print("[2/3] learned vs random policy (same env) ...")
    learned = _greedy_return(env, Q)
    rand = sum(_random_return(env, s) for s in range(5)) / 5
    print(f"      learned greedy return={learned:.0f}   random return={rand:.0f}   "
          f"=> {'LEARNED beats random' if learned > rand else 'no improvement'}")
    print("[3/3] saving learned policy ...")
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "red_q.json").write_text(json.dumps(Q.tolist()), encoding="utf-8")
    (MODELS / "red_q_card.json").write_text(json.dumps({
        "type": "tabular_q_learning_red", "states": 32, "actions": N_ACTIONS,
        "channels": CHANNELS, "intensities": INTENSITIES,
        "reward": "mission_risk - 25*new_rule_detections",
        "training_return_by_phase": means, "learned_return": round(learned, 1),
        "random_return": round(rand, 1),
    }, indent=2), encoding="utf-8")
    print("      wrote ml/models/red_q.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
