"""Ticket 15 -- SITL adapter STUB.

A placeholder for a future PX4/ArduPilot Software-In-The-Loop integration. It is
constructable WITHOUT any external connection and performs NO real MAVLink transmission
and NO network I/O. Every method returns a safe stub result (never NotImplementedError),
so the rest of the system can be wired against the SITL interface today.
"""
from __future__ import annotations

from adapters.simulator_adapter import ActionResult, BaseSimulatorAdapter
from simulator.models import MissionTick, create_nominal_tick


class SITLAdapterStub(BaseSimulatorAdapter):
    def __init__(self, endpoint: str | None = None, *, max_ticks: int = 0):
        # endpoint is recorded only; NO connection is opened.
        self.endpoint = endpoint
        self.connected = False
        self.max_ticks = max_ticks
        self._i = 0

    def get_tick(self) -> MissionTick | None:
        """Return a safe nominal tick placeholder (no real telemetry is read)."""
        if self.max_ticks and self._i >= self.max_ticks:
            return None
        self._i += 1
        return create_nominal_tick(float(self._i - 1), scenario_id="sitl_stub")

    def apply_defense_action(self, action: str) -> ActionResult:
        # A real integration would translate this into a guarded, authorized command to
        # the SITL backend. The stub only records intent.
        return ActionResult(
            action=action,
            applied=False,
            note="SITL stub: no real vehicle control; a real integration would forward "
                 "this AUTO_POLICY action to PX4/ArduPilot SITL.",
        )
