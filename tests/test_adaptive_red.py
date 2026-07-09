"""Adaptive AI red-team agent tests -- verify it perceives, escalates, and adapts."""
from __future__ import annotations

from agents.adaptive_red_agent import AdaptiveRedAgent, CHANNELS

_HEALTHY = {k: 100.0 for k in
            ("pnt_trust", "c2_resilience", "bus_integrity", "link_security", "sensor_consistency")}


def _blue(overrides=None):
    s = dict(_HEALTHY)
    if overrides:
        s.update(overrides)
    return {"scores": s}


def test_opens_on_a_channel_stealthy():
    red = AdaptiveRedAgent()
    mv = red.decide(0.0, _blue())
    assert mv.channel in CHANNELS
    assert mv.intensity == 0.30                      # starts stealthy


def test_escalates_when_undetected():
    red = AdaptiveRedAgent(escalate_after=2)
    intensities = [red.decide(float(i), _blue()).intensity for i in range(8)]
    assert intensities[-1] > intensities[0]          # pushed harder while unseen
    assert max(intensities) <= 1.0


def test_switches_channel_when_detected():
    red = AdaptiveRedAgent()
    first = red.decide(0.0, _blue()).channel
    # blue now degrades the attacked channel's score -> red must perceive + switch
    key = {"pnt": "pnt_trust", "c2": "c2_resilience", "can": "bus_integrity",
           "link": "link_security", "sensor": "sensor_consistency"}[first]
    mv = red.decide(1.0, _blue({key: 40.0}))
    assert mv.channel != first                       # adapted away from the burned channel
    assert first in red.burned


def test_burns_all_then_presses():
    red = AdaptiveRedAgent()
    keymap = {"pnt": "pnt_trust", "c2": "c2_resilience", "can": "bus_integrity",
              "link": "link_security", "sensor": "sensor_consistency"}
    for i in range(20):
        cur = red.target or red.decide(float(i), _blue()).channel
        red.decide(float(i), _blue({keymap[cur]: 30.0}))   # always "detected"
    assert len(red.burned) == len(CHANNELS)          # exhausts every channel
