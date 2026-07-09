"""Adaptive adversarial RED agent -- an AI attacker, not a scripted replay.

Each tick it PERCEIVES the blue state (trust scores, what blue is defending, defense
state), DECIDES its next move, and ACTS -- a genuine perceive->decide->act adversary
that adapts to the defender:

  * evasion   : opens on the channel where blue is currently WEAKEST (highest trust),
                starting stealthy (sub-threshold) to avoid tripping the rule IDS;
  * escalation: if a channel stays undetected, it pushes HARDER (raises intensity);
  * adaptation: the moment blue detects/degrades a channel, it marks it "burned" and
                SWITCHES to a fresh channel -- the cat-and-mouse that makes it AI-vs-AI.

Optional LLM policy: with ANTHROPIC_API_KEY set, an LLM can pick the next channel from
the blue state ( _llm_choice ); the deterministic adaptive policy is the fallback so it
runs with no key. All attacks remain MOCK MissionTick field mutations (no real effects).
"""
from __future__ import annotations

from dataclasses import dataclass

from simulator.attack_injector import AttackInjector


def apply_channel(tick, channel: str, x: float) -> None:
    """Apply one channel's attack to a tick at intensity x in [0,1] (mock mutation).

    Shared by the heuristic AdaptiveRedAgent and the RL-trained red so both drive the
    exact same attack primitives.
    """
    if channel == "pnt":
        if x < 0.6:
            AttackInjector.apply_pnt_bias(tick, 2.0 + x * 1.5, 1.0)      # stealth: sub-threshold
        else:
            AttackInjector.apply_pnt_drift(tick, 6.0 + x * 12.0)         # overt: trips the rule
    elif channel == "c2":
        AttackInjector.apply_c2_latency(tick, 60.0 + x * 300.0, 1.0)
        AttackInjector.apply_packet_loss(tick, x * 0.4, 2.0 + x * 4.0, 1.0)
    elif channel == "can":
        if x < 0.6:
            AttackInjector.apply_can_stealth(tick, 100.0 + x * 130.0, 1.0)
        else:
            AttackInjector.apply_can_flood(tick, 5.0, x)
    elif channel == "link":
        AttackInjector.apply_rf_jamming(tick, -60.0 - x * 40.0, 15.0 + x * 25.0, 1.0)
    elif channel == "sensor":
        AttackInjector.apply_sensor_timestamp_skew(tick, 100.0 + x * 500.0, 1.0)


# channel -> the trust score blue would use to notice it
_SCORE_KEY = {
    "pnt": "pnt_trust", "c2": "c2_resilience", "can": "bus_integrity",
    "link": "link_security", "sensor": "sensor_consistency",
}
CHANNELS = list(_SCORE_KEY)


@dataclass
class RedMove:
    t: float
    channel: str
    intensity: float
    reason: str
    perceived_detected: bool
    kind: str = ""          # for the LLM/metrics (attack-kind label)
    event: str = ""


class AdaptiveRedAgent:
    def __init__(self, *, prefer_llm: bool = False, escalate_after: int = 3):
        self.prefer_llm = prefer_llm
        self.escalate_after = escalate_after
        self.target: str | None = None
        self.intensity = 0.0
        self.burned: set[str] = set()
        self._undetected = 0
        self.moves: list[RedMove] = []
        self.attack_events: list[RedMove] = []   # one per NEW channel opened (for the LLM)

    # ------------------------------------------------------- perception
    # blue의 채널별 규칙 트리거 이름 (red가 '내가 탐지됐다'를 명시적으로 인지하는 신호)
    _CH_TRIGGER = {"pnt": "pnt_degradation", "c2": "c2_degradation", "can": "can_bus_anomaly",
                   "link": "rf_link_anomaly", "sensor": "sensor_skew"}

    @classmethod
    def _detected(cls, channel: str, blue: dict) -> bool:
        """Red는 blue가 이 채널을 '탐지/대응'했다고 인지하면 True. 즉 red는 blue의 반응을 보고 바꾼다:
        ① 그 채널의 규칙 트리거가 떴거나, ② blue가 방어상태를 격상(CONSTRAINED+)해 대응했거나,
        ③ 그 채널 신뢰점수가 떨어졌을 때(대응의 결과)."""
        trig = cls._CH_TRIGGER.get(channel) in blue.get("triggers", [])
        responded = blue.get("defense_state", "NORMAL") not in ("NORMAL", "CAUTION")
        score_low = blue["scores"].get(_SCORE_KEY[channel], 100.0) < 85.0
        return trig or responded or score_low

    def _pick_fresh(self, blue: dict) -> str | None:
        avail = [c for c in CHANNELS if c not in self.burned]
        if not avail:
            return None
        if self.prefer_llm:
            choice = self._llm_choice(avail, blue)
            if choice in avail:
                return choice
        # heuristic: attack where blue is strongest/least-suspicious (highest trust)
        return max(avail, key=lambda c: blue["scores"].get(_SCORE_KEY[c], 100.0))

    def _llm_choice(self, avail: list, blue: dict):  # pragma: no cover - needs API key
        try:
            import anthropic
            client = anthropic.Anthropic()
            prompt = (f"You are a red-team planner. Blue trust scores: "
                      f"{ {c: blue['scores'].get(_SCORE_KEY[c]) for c in CHANNELS} }. "
                      f"Available channels: {avail}. Reply with ONE channel name to attack "
                      f"(pick the least-defended). Just the word.")
            r = client.messages.create(model="claude-opus-4-8", max_tokens=20,
                                       messages=[{"role": "user", "content": prompt}])
            return next(b.text for b in r.content if b.type == "text").strip().lower()
        except Exception:
            return None

    # ------------------------------------------------------- decision
    def decide(self, t: float, blue: dict) -> RedMove:
        reason = ""
        opened_new = False
        if self.target is None:
            self.target = self._pick_fresh(blue)
            self.intensity, self._undetected, opened_new = 0.30, 0, True
            reason = f"open on weakest channel ({self.target}), stealth"
            detected = False
        else:
            detected = self._detected(self.target, blue)
            if detected:
                self.burned.add(self.target)
                nxt = self._pick_fresh(blue)
                if nxt is None:
                    self.intensity = min(1.0, self.intensity + 0.3)
                    reason = f"all channels burned -> press {self.target} harder"
                else:
                    reason = f"blue detected {self.target} -> SWITCH to {nxt} (adapt)"
                    self.target, self.intensity, opened_new = nxt, 0.30, True
                self._undetected = 0
            else:
                self._undetected += 1
                if self._undetected >= self.escalate_after and self.intensity < 1.0:
                    self.intensity = min(1.0, self.intensity + 0.25)
                    self._undetected = 0
                    reason = f"{self.target} still undetected -> ESCALATE to {self.intensity:.2f}"
                else:
                    reason = f"hold {self.target} at {self.intensity:.2f} (staying stealthy)"
        mv = RedMove(t=t, channel=self.target, intensity=round(self.intensity, 2),
                     reason=reason, perceived_detected=detected,
                     kind=self._kind(self.target), event=f"attack_{self.target}")
        self.moves.append(mv)
        if opened_new:
            self.attack_events.append(mv)
        return mv

    @staticmethod
    def _kind(channel: str) -> str:
        return {"pnt": "pnt_bias", "c2": "c2_latency", "can": "can_stealth",
                "link": "rf_jamming", "sensor": "sensor_skew"}[channel]

    # ------------------------------------------------------- action (mock mutation)
    def apply(self, tick, mv: RedMove) -> None:
        apply_channel(tick, mv.channel, mv.intensity)
