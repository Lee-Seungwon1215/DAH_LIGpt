"""Ticket 2 -- deterministic baseline mission simulator (no attacks).

Reads a scenario JSON and emits one healthy ``MissionTick`` per tick. The UAV's
``true_pos`` advances linearly along the waypoint polyline; ``gps_pos`` / ``ins_pos``
track ``true_pos`` with small, deterministic (seeded) noise. C2 / mission / sensor
fields stay inside their nominal bands.

Attacks are NOT applied here -- the RedAgent (Ticket 3) mutates these baseline ticks.
The baseline_tick(t) function is pure w.r.t. (scenario, t): noise is seeded from
(seed, t) so results are identical regardless of iteration order.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from simulator.models import (
    C2State,
    CANBusState,
    MissionPlanState,
    MissionTick,
    Position,
    SensorState,
    SwarmState,
    UAVState,
    UGVState,
    UGV_WAITING,
    distance,
)

DEFAULT_TIMELINE_PATH = Path("results/mission_timeline.jsonl")


class MissionSimulator:
    def __init__(self, scenario: dict):
        self.scenario = scenario
        self.scenario_id = scenario["scenario_id"]
        self.mission = scenario.get("mission", "uav_route_recon_for_ugv")
        self.seed = int(scenario.get("seed", 0))
        self.duration_s = float(scenario.get("duration_s", 60))
        self.tick_s = float(scenario.get("tick_s", 1))
        if "waypoints" not in scenario:
            raise ValueError(
                f"scenario '{self.scenario_id}' has no 'waypoints' -- it is not a mission "
                f"scenario. (The agent-trust fixture runs with: "
                f"python -m agents.agent_trust_guard <file>.)")
        self.waypoints = [Position.from_dict(w) for w in scenario["waypoints"]]
        self._waypoint_ids = [int(w["id"]) for w in scenario["waypoints"]]
        self.mission_plan = scenario.get("mission_plan", {})
        self.timeline = scenario.get("timeline", [])
        self.expected_blue_actions = scenario.get("expected_blue_actions", [])
        self._approved_hash = self.mission_plan.get("approved_hash", "mission_hash_v1")
        self._version = int(self.mission_plan.get("version", 1))
        self._command_source = self.mission_plan.get("command_source", "GCS_AUTH")
        self.swarm_nodes = scenario.get("swarm_nodes")   # S3: fleet size (None = single vehicle)

    # ------------------------------------------------------------------ IO
    @classmethod
    def from_file(cls, path: str | Path) -> "MissionSimulator":
        scenario = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(scenario)

    # ----------------------------------------------------- geometry helpers
    def _cumulative_lengths(self) -> list[float]:
        lengths = [0.0]
        for a, b in zip(self.waypoints, self.waypoints[1:]):
            lengths.append(lengths[-1] + distance(a, b))
        return lengths

    def _true_pos_at(self, t: float) -> Position:
        """Interpolate position along the waypoint polyline by fraction t/duration."""
        if len(self.waypoints) == 1:
            wp = self.waypoints[0]
            return Position(wp.x, wp.y, wp.z)
        cum = self._cumulative_lengths()
        total = cum[-1]
        if total == 0:
            wp = self.waypoints[0]
            return Position(wp.x, wp.y, wp.z)
        frac = max(0.0, min(1.0, t / self.duration_s))
        target = frac * total
        for i in range(len(self.waypoints) - 1):
            if target <= cum[i + 1] or i == len(self.waypoints) - 2:
                seg_len = cum[i + 1] - cum[i]
                local = 0.0 if seg_len == 0 else (target - cum[i]) / seg_len
                a, b = self.waypoints[i], self.waypoints[i + 1]
                return Position(
                    a.x + (b.x - a.x) * local,
                    a.y + (b.y - a.y) * local,
                    a.z + (b.z - a.z) * local,
                )
        last = self.waypoints[-1]
        return Position(last.x, last.y, last.z)

    def _current_waypoint_id(self, t: float) -> int:
        cum = self._cumulative_lengths()
        total = cum[-1]
        if total == 0:
            return self._waypoint_ids[0]
        target = max(0.0, min(1.0, t / self.duration_s)) * total
        for i in range(len(self.waypoints) - 1):
            if target <= cum[i + 1]:
                return self._waypoint_ids[i]
        return self._waypoint_ids[-1]

    # ---------------------------------------------------- baseline tick gen
    def baseline_tick(self, t: float) -> MissionTick:
        rng = random.Random(f"{self.seed}:{t}")

        def jitter(scale: float) -> float:
            return (rng.random() - 0.5) * 2.0 * scale

        true_pos = self._true_pos_at(t)
        prev_true = self._true_pos_at(max(0.0, t - self.tick_s))

        # gps/ins track truth with small INDEPENDENT deterministic noise.
        gps_pos = Position(true_pos.x + jitter(0.10), true_pos.y + jitter(0.10), true_pos.z + jitter(0.05))
        ins_pos = Position(true_pos.x + jitter(0.10), true_pos.y + jitter(0.10), true_pos.z + jitter(0.05))
        imu_delta = Position(true_pos.x - prev_true.x, true_pos.y - prev_true.y, true_pos.z - prev_true.z)
        seg_speed = distance(true_pos, prev_true) / self.tick_s if self.tick_s else 0.0

        uav = UAVState(
            true_pos=true_pos,
            gps_pos=gps_pos,
            ins_pos=ins_pos,
            imu_delta=imu_delta,
            velocity_mps=round(seg_speed if seg_speed > 0 else 15.0 + jitter(0.5), 4),
            accel_mps2=round(0.5 + jitter(0.2), 4),
            waypoint_id=self._current_waypoint_id(t),
            gps_time_offset_ms=0.0,
        )
        c2 = C2State(
            seq=int(round(t / self.tick_s)),
            latency_ms=round(55.0 + jitter(12.0), 3),   # ~43..67, inside 40..80
            packet_loss_window=round(max(0.0, 0.01 + jitter(0.008)), 4),
            heartbeat_gap_s=round(max(0.0, 0.5 + jitter(0.2)), 4),
            stale_ratio=round(max(0.0, 0.02 + jitter(0.015)), 4),
            sequence_gap_count=0,
        )
        mission = MissionPlanState(
            approved_hash=self._approved_hash,
            current_hash=self._approved_hash,
            version=self._version,
            command_source=self._command_source,
            geofence_violation_predicted=False,
            waypoint_sequence_valid=True,
            last_verified_plan_available=True,
        )
        sensor = SensorState(
            timestamp_skew_ms=round(20.0 + jitter(10.0), 3),
            object_confidence=round(min(1.0, 0.95 + jitter(0.02)), 4),
            # The sensor independently measures the world (which sits at true_pos):
            # comparing this to gps_pos is a legitimate cross-check, NOT use of ground truth.
            object_pos=Position(true_pos.x + jitter(0.3), true_pos.y + jitter(0.3), true_pos.z),
            sensor_rate_hz=10.0,
        )
        return MissionTick(
            t=t,
            scenario_id=self.scenario_id,
            uav=uav,
            c2=c2,
            mission=mission,
            sensor=sensor,
            ugv=UGVState(state=UGV_WAITING, hold_reason=None),
            labels=[],
            # nominal CAN bus with small deterministic jitter so the learned NN detector
            # has a real "normal" distribution to model (kept inside rule-healthy bands).
            can=CANBusState(
                min_iat_ms=round(11.0 + jitter(0.5), 4),      # > 10 -> no rule penalty
                msg_rate_hz=round(95.0 + jitter(4.0), 3),     # < 100 -> no rule penalty
                unknown_id_count=0, secoc_valid=True, replay_suspected=False,
            ),
            swarm=SwarmState(node_count=int(self.swarm_nodes)) if self.swarm_nodes else None,
        )

    # -------------------------------------------------------------- driving
    def num_ticks(self) -> int:
        return int(round(self.duration_s / self.tick_s)) + 1

    def iter_baseline_ticks(self):
        for i in range(self.num_ticks()):
            yield self.baseline_tick(round(i * self.tick_s, 6))

    def __iter__(self):
        return self.iter_baseline_ticks()

    def run(self, output_path: str | Path = DEFAULT_TIMELINE_PATH) -> list[MissionTick]:
        """Generate all baseline ticks and write them to a JSONL timeline."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        ticks: list[MissionTick] = []
        with out.open("w", encoding="utf-8") as fh:
            for tick in self.iter_baseline_ticks():
                ticks.append(tick)
                fh.write(json.dumps(tick.to_dict()) + "\n")
        return ticks


def _main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: python -m simulator.mission_simulator <scenario.json>")
        return 2
    sim = MissionSimulator.from_file(argv[1])
    ticks = sim.run()
    print(
        f"[simulator] scenario={sim.scenario_id} ticks={len(ticks)} "
        f"-> {DEFAULT_TIMELINE_PATH}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))
