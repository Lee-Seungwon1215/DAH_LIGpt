"""Ticket 1 -- shared dataclass models for the Mock Simulator and all agents.

Design notes / safety:
  * ``UAVState.true_pos`` is **simulator ground truth only**. The Observer and Defense
    agents MUST NOT use it directly for trust judgements -- trust is derived from the
    *observable* fields (gps_pos, ins_pos, sensor readings, C2/mission state). true_pos
    exists so the simulator can move the vehicle and so tests can assert that an attack
    left the ground truth untouched.
  * ``gps_pos`` is the externally-supplied PNT value an attacker can perturb.
  * ``ins_pos`` is the inertial (IMU/INS) estimate. PNT Trust looks at gps_pos vs ins_pos.
  * ``command_source`` is one of {GCS_AUTH, GCS_UNAUTH, UNKNOWN, REPLAYED}.

Every model provides ``to_dict()`` / ``from_dict()`` and is JSON-serialisable.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

# ---------------------------------------------------------------------------
# Enumerated string constants (kept as plain strings for JSON friendliness)
# ---------------------------------------------------------------------------
COMMAND_SOURCES = ("GCS_AUTH", "GCS_UNAUTH", "UNKNOWN", "REPLAYED")
TRUSTED_COMMAND_SOURCES = ("GCS_AUTH",)

# UGV lifecycle states
UGV_WAITING = "WAITING"
UGV_READY_TO_MOVE = "READY_TO_MOVE"
UGV_MOVING = "MOVING"
UGV_HOLD = "HOLD"
UGV_REROUTING = "REROUTING"
UGV_RECOVERY = "RECOVERY"
UGV_MISSION_COMPLETE = "MISSION_COMPLETE"

UGV_STATES = (
    UGV_WAITING,
    UGV_READY_TO_MOVE,
    UGV_MOVING,
    UGV_HOLD,
    UGV_REROUTING,
    UGV_RECOVERY,
    UGV_MISSION_COMPLETE,
)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
@dataclass
class Position:
    x: float
    y: float
    z: float = 0.0

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "z": self.z}

    @classmethod
    def from_dict(cls, d: dict) -> "Position":
        return cls(x=float(d["x"]), y=float(d["y"]), z=float(d.get("z", 0.0)))


def distance(a: Position, b: Position) -> float:
    """Euclidean distance between two positions (metres)."""
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


# ---------------------------------------------------------------------------
# Telemetry / state models
# ---------------------------------------------------------------------------
@dataclass
class UAVState:
    true_pos: Position          # simulator-only ground truth (never used for trust)
    gps_pos: Position           # possibly-attacked external PNT value
    ins_pos: Position           # inertial estimate
    imu_delta: Position         # per-tick inertial displacement
    velocity_mps: float
    accel_mps2: float
    waypoint_id: int
    gps_time_offset_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "true_pos": self.true_pos.to_dict(),
            "gps_pos": self.gps_pos.to_dict(),
            "ins_pos": self.ins_pos.to_dict(),
            "imu_delta": self.imu_delta.to_dict(),
            "velocity_mps": self.velocity_mps,
            "accel_mps2": self.accel_mps2,
            "waypoint_id": self.waypoint_id,
            "gps_time_offset_ms": self.gps_time_offset_ms,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "UAVState":
        return cls(
            true_pos=Position.from_dict(d["true_pos"]),
            gps_pos=Position.from_dict(d["gps_pos"]),
            ins_pos=Position.from_dict(d["ins_pos"]),
            imu_delta=Position.from_dict(d["imu_delta"]),
            velocity_mps=float(d["velocity_mps"]),
            accel_mps2=float(d["accel_mps2"]),
            waypoint_id=int(d["waypoint_id"]),
            gps_time_offset_ms=float(d.get("gps_time_offset_ms", 0.0)),
        )


@dataclass
class C2State:
    seq: int
    latency_ms: float
    packet_loss_window: float
    heartbeat_gap_s: float
    stale_ratio: float
    sequence_gap_count: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "C2State":
        return cls(
            seq=int(d["seq"]),
            latency_ms=float(d["latency_ms"]),
            packet_loss_window=float(d["packet_loss_window"]),
            heartbeat_gap_s=float(d["heartbeat_gap_s"]),
            stale_ratio=float(d["stale_ratio"]),
            sequence_gap_count=int(d.get("sequence_gap_count", 0)),
        )


@dataclass
class MissionPlanState:
    approved_hash: str
    current_hash: str
    version: int
    command_source: str
    geofence_violation_predicted: bool
    waypoint_sequence_valid: bool = True
    last_verified_plan_available: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MissionPlanState":
        return cls(
            approved_hash=str(d["approved_hash"]),
            current_hash=str(d["current_hash"]),
            version=int(d["version"]),
            command_source=str(d["command_source"]),
            geofence_violation_predicted=bool(d["geofence_violation_predicted"]),
            waypoint_sequence_valid=bool(d.get("waypoint_sequence_valid", True)),
            last_verified_plan_available=bool(d.get("last_verified_plan_available", True)),
        )

    @property
    def hash_mismatch(self) -> bool:
        return self.current_hash != self.approved_hash

    @property
    def command_source_untrusted(self) -> bool:
        return self.command_source not in TRUSTED_COMMAND_SOURCES


@dataclass
class SensorState:
    timestamp_skew_ms: float
    object_confidence: float
    object_pos: Position
    sensor_rate_hz: float = 10.0

    def to_dict(self) -> dict:
        return {
            "timestamp_skew_ms": self.timestamp_skew_ms,
            "object_confidence": self.object_confidence,
            "object_pos": self.object_pos.to_dict(),
            "sensor_rate_hz": self.sensor_rate_hz,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SensorState":
        return cls(
            timestamp_skew_ms=float(d["timestamp_skew_ms"]),
            object_confidence=float(d["object_confidence"]),
            object_pos=Position.from_dict(d["object_pos"]),
            sensor_rate_hz=float(d.get("sensor_rate_hz", 10.0)),
        )


@dataclass
class CANBusState:
    """UGV internal bus (S1). Observable, non-ground-truth CAN health signals."""
    min_iat_ms: float = 10.0        # min inter-arrival time across control IDs (nominal ~10ms)
    msg_rate_hz: float = 100.0      # bus message rate (nominal ~100 Hz)
    unknown_id_count: int = 0       # frames with non-allowlisted CAN IDs
    secoc_valid: bool = True        # SecOC (Secure Onboard Communication) MAC verified
    replay_suspected: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "CANBusState":
        d = d or {}
        return cls(
            min_iat_ms=float(d.get("min_iat_ms", 10.0)),
            msg_rate_hz=float(d.get("msg_rate_hz", 100.0)),
            unknown_id_count=int(d.get("unknown_id_count", 0)),
            secoc_valid=bool(d.get("secoc_valid", True)),
            replay_suspected=bool(d.get("replay_suspected", False)),
        )


@dataclass
class LinkState:
    """RF / comms-link security (S2 MAVLink + S3 jamming/WiFi/LTE). Observable only."""
    rssi_dbm: float = -60.0             # received signal strength (nominal ~-60)
    noise_floor_dbm: float = -95.0      # noise floor (nominal ~-95); jamming raises it
    deauth_rate_hz: float = 0.0         # WiFi/BT deauth frame rate (nominal 0)
    rogue_ap_suspected: bool = False    # evil-twin / rogue AP
    cell_id_trusted: bool = True        # LTE/5G cell (IMSI-catcher -> False)
    mavlink_signature_valid: bool = True   # MAVLink v2 message signing
    unsigned_command_ratio: float = 0.0    # fraction of unsigned/injected commands

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "LinkState":
        d = d or {}
        return cls(
            rssi_dbm=float(d.get("rssi_dbm", -60.0)),
            noise_floor_dbm=float(d.get("noise_floor_dbm", -95.0)),
            deauth_rate_hz=float(d.get("deauth_rate_hz", 0.0)),
            rogue_ap_suspected=bool(d.get("rogue_ap_suspected", False)),
            cell_id_trusted=bool(d.get("cell_id_trusted", True)),
            mavlink_signature_valid=bool(d.get("mavlink_signature_valid", True)),
            unsigned_command_ratio=float(d.get("unsigned_command_ratio", 0.0)),
        )

    @property
    def snr_db(self) -> float:
        return self.rssi_dbm - self.noise_floor_dbm


@dataclass
class SwarmState:
    """Multi-node swarm consensus view (S3 swarm). Optional (single-vehicle -> None)."""
    node_count: int = 1
    consensus_agreement: float = 1.0    # fraction of nodes agreeing on tasking (BFT view)
    rogue_node_count: int = 0           # nodes emitting inconsistent/forged consensus msgs
    quarantined_node_count: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "SwarmState | None":
        if d is None:
            return None
        return cls(
            node_count=int(d.get("node_count", 1)),
            consensus_agreement=float(d.get("consensus_agreement", 1.0)),
            rogue_node_count=int(d.get("rogue_node_count", 0)),
            quarantined_node_count=int(d.get("quarantined_node_count", 0)),
        )


@dataclass
class UGVState:
    state: str
    hold_reason: str | None = None

    def to_dict(self) -> dict:
        return {"state": self.state, "hold_reason": self.hold_reason}

    @classmethod
    def from_dict(cls, d: dict) -> "UGVState":
        return cls(state=str(d["state"]), hold_reason=d.get("hold_reason"))


@dataclass
class MissionTick:
    t: float
    scenario_id: str
    uav: UAVState
    c2: C2State
    mission: MissionPlanState
    sensor: SensorState
    ugv: UGVState
    labels: list[str] = field(default_factory=list)
    can: CANBusState = field(default_factory=CANBusState)   # S1 UGV bus
    link: LinkState = field(default_factory=LinkState)      # S2/S3 RF+comms link
    swarm: "SwarmState | None" = None                        # S3 swarm (optional)

    def to_dict(self) -> dict:
        return {
            "t": self.t,
            "scenario_id": self.scenario_id,
            "uav": self.uav.to_dict(),
            "c2": self.c2.to_dict(),
            "mission": self.mission.to_dict(),
            "sensor": self.sensor.to_dict(),
            "ugv": self.ugv.to_dict(),
            "labels": list(self.labels),
            "can": self.can.to_dict(),
            "link": self.link.to_dict(),
            "swarm": self.swarm.to_dict() if self.swarm else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MissionTick":
        return cls(
            t=float(d["t"]),
            scenario_id=str(d["scenario_id"]),
            uav=UAVState.from_dict(d["uav"]),
            c2=C2State.from_dict(d["c2"]),
            mission=MissionPlanState.from_dict(d["mission"]),
            sensor=SensorState.from_dict(d["sensor"]),
            ugv=UGVState.from_dict(d["ugv"]),
            labels=list(d.get("labels", [])),
            can=CANBusState.from_dict(d.get("can")),
            link=LinkState.from_dict(d.get("link")),
            swarm=SwarmState.from_dict(d.get("swarm")),
        )


# ---------------------------------------------------------------------------
# Factory: a clean, attack-free "nominal" tick.
# ---------------------------------------------------------------------------
def create_nominal_tick(t: float, scenario_id: str = "normal") -> MissionTick:
    """Return a healthy MissionTick whose every trust score should be >= 85.

    Values are deterministic (no randomness) so tests can rely on them.
    """
    true_pos = Position(0.0, 0.0, 80.0)
    return MissionTick(
        t=t,
        scenario_id=scenario_id,
        uav=UAVState(
            true_pos=Position(true_pos.x, true_pos.y, true_pos.z),
            gps_pos=Position(true_pos.x, true_pos.y, true_pos.z),
            ins_pos=Position(true_pos.x, true_pos.y, true_pos.z),
            imu_delta=Position(0.0, 0.0, 0.0),
            velocity_mps=15.0,
            accel_mps2=0.5,
            waypoint_id=0,
            gps_time_offset_ms=0.0,
        ),
        c2=C2State(
            seq=int(t),
            latency_ms=55.0,
            packet_loss_window=0.01,
            heartbeat_gap_s=0.5,
            stale_ratio=0.02,
            sequence_gap_count=0,
        ),
        mission=MissionPlanState(
            approved_hash="mission_hash_v1",
            current_hash="mission_hash_v1",
            version=1,
            command_source="GCS_AUTH",
            geofence_violation_predicted=False,
            waypoint_sequence_valid=True,
            last_verified_plan_available=True,
        ),
        sensor=SensorState(
            timestamp_skew_ms=20.0,
            object_confidence=0.95,
            object_pos=Position(true_pos.x, true_pos.y, true_pos.z),
            sensor_rate_hz=10.0,
        ),
        ugv=UGVState(state=UGV_WAITING, hold_reason=None),
        labels=[],
    )
