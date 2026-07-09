"""Ticket 15 -- simulator adapter interface + Mock adapter.

Defines a stable boundary so a future PX4/ArduPilot SITL integration can slot in behind
the same interface the pipeline already uses. The Mock adapter wraps the local
MissionSimulator (+ RedAgent). No real vehicle/MAVLink/network control anywhere.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from agents.defense_agent import DefenseAgent
from agents.red_agent import RedAgent
from simulator.mission_simulator import MissionSimulator
from simulator.models import MissionTick

AUTHZ = "AUTO_POLICY"


@dataclass
class ActionResult:
    action: str
    applied: bool
    note: str
    authorization: str = AUTHZ
    human_intervention: bool = False

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "applied": self.applied,
            "note": self.note,
            "authorization": self.authorization,
            "human_intervention": self.human_intervention,
        }


class BaseSimulatorAdapter(ABC):
    """Interface between the mission-assurance pipeline and a simulator/vehicle backend."""

    @abstractmethod
    def get_tick(self) -> MissionTick | None:
        """Return the next MissionTick, or None when the run is complete."""

    @abstractmethod
    def apply_defense_action(self, action: str) -> ActionResult:
        """Apply an authorized defense action to the backend. Mock/stub only."""

    def reset(self) -> None:  # optional
        pass


class MockSimulatorAdapter(BaseSimulatorAdapter):
    def __init__(self, scenario_path: str | Path, *, with_red: bool = True):
        self.sim = MissionSimulator.from_file(scenario_path)
        self.red = RedAgent.from_scenario(self.sim.scenario) if with_red else None
        self.defense = DefenseAgent(tick_s=self.sim.tick_s)
        self._i = 0
        self._last_tick: MissionTick | None = None

    def get_tick(self) -> MissionTick | None:
        if self._i >= self.sim.num_ticks():
            return None
        t = round(self._i * self.sim.tick_s, 6)
        tick = self.sim.baseline_tick(t)
        if self.red is not None:
            self.red.apply(tick, t)
        self._last_tick = tick
        self._i += 1
        return tick

    def apply_defense_action(self, action: str) -> ActionResult:
        if self._last_tick is None:
            return ActionResult(action, applied=False, note="no tick available yet")
        effect = self.defense.apply_action(action, self._last_tick)
        if self.red is not None:
            self.red.notify_defense_action(action)
        return ActionResult(action, applied=True, note=effect.get("note", ""))

    def reset(self) -> None:
        self._i = 0
        self._last_tick = None
        self.red = RedAgent.from_scenario(self.sim.scenario) if self.red is not None else None
