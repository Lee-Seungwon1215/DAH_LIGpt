"""Ticket 1 -- data model tests."""
from __future__ import annotations

import json

from simulator.models import (
    MissionTick,
    Position,
    UGV_WAITING,
    create_nominal_tick,
    distance,
)


def test_position_distance():
    assert distance(Position(0, 0, 0), Position(3, 4, 0)) == 5.0
    assert distance(Position(0, 0, 0), Position(0, 0, 0)) == 0.0


def test_missiontick_round_trip():
    tick = create_nominal_tick(0.0, scenario_id="normal")
    restored = MissionTick.from_dict(tick.to_dict())
    assert restored.to_dict() == tick.to_dict()
    assert restored.uav.gps_pos.z == tick.uav.gps_pos.z
    assert restored.mission.command_source == "GCS_AUTH"


def test_missiontick_is_json_serialisable():
    tick = create_nominal_tick(5.0)
    encoded = json.dumps(tick.to_dict())
    decoded = MissionTick.from_dict(json.loads(encoded))
    assert decoded.t == 5.0
    assert decoded.scenario_id == "normal"


def test_nominal_tick_defaults_are_healthy():
    tick = create_nominal_tick(0.0)
    # UGV starts WAITING.
    assert tick.ugv.state == UGV_WAITING
    assert tick.ugv.hold_reason is None
    # gps/ins agree -> zero PNT error.
    assert distance(tick.uav.gps_pos, tick.uav.ins_pos) == 0.0
    # mission plan is verified and trusted.
    assert tick.mission.approved_hash == tick.mission.current_hash
    assert not tick.mission.hash_mismatch
    assert not tick.mission.command_source_untrusted
    assert not tick.mission.geofence_violation_predicted
    # C2 nominal band.
    assert tick.c2.latency_ms < 120
    assert tick.c2.packet_loss_window < 0.05
    assert tick.c2.heartbeat_gap_s < 1.5
    # sensor nominal band.
    assert tick.sensor.object_confidence > 0.9
    assert abs(tick.sensor.timestamp_skew_ms) < 200


def test_hash_mismatch_property():
    tick = create_nominal_tick(0.0)
    tick.mission.current_hash = "mission_hash_attacked"
    assert tick.mission.hash_mismatch is True


def test_command_source_untrusted_property():
    tick = create_nominal_tick(0.0)
    tick.mission.command_source = "UNKNOWN"
    assert tick.mission.command_source_untrusted is True
