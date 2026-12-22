"""MAVLink telemetry into a Flight: a .tlog recorded from ArduPlane SITL
(test/data/sitl_short.tlog: about 3 minutes of a mission at 4000 m, the
telemetry at Mission Planner's usual rates, with the parameter and mission
downloads a ground station makes on connecting)."""

import socket
import time

import numpy as np
from pytest import approx, fixture

from flightdata import Flight
from flightdata.flight.mavlink import MavlinkListener, MavlinkRecord

TLOG = "test/data/sitl_short.tlog"
EXTRA = {"VFR_HUD": {"throttle_vfr": "throttle"}, "MISSION_CURRENT": {"mission_item": "seq"}}


@fixture(scope="module")
def record():
    return MavlinkRecord.read_tlog(TLOG, EXTRA)


@fixture(scope="module")
def fl(record):
    return record.flight()


def _messages():
    from pymavlink import mavutil

    mlog = mavutil.mavlink_connection(TLOG, notimestamps=False)
    out = []
    while (m := mlog.recv_msg()) is not None:
        out.append(m)
    return out


def test_the_vehicle_and_its_downloads(record):
    assert record.sysid == 1
    assert record.mission_complete and record.mission.command.iloc[1] == 22  # takeoff
    assert len(record.parameter_values) > 1000
    assert record.ekf_origin[2] == approx(4000, abs=1)
    assert record.utc_offset() > 1.7e9


def test_flight_columns_and_time_base(fl):
    d = fl.data
    for c in ["attitude_roll", "pos_latitude", "velocity_N", "position_N", "air_speed", "air_pressure", "wind_N",
              "battery_voltage", "battery_totalenergy", "acceleration_z", "flightmode_b", "throttle_vfr", "mission_item"]:
        assert c in d and d[c].notna().mean() > 0.9, c
    dt = np.diff(d.time_flight)
    assert np.median(dt) == approx(0.25, abs=0.02)  # ATTITUDE at 4 Hz
    assert (d.time_actual - d.time_flight).std() < 1e-6  # UTC from SYSTEM_TIME
    assert d.pos_altitude.max() > 4250  # climbed out from the 4000 m site
    assert d.air_pressure.iloc[0] == approx(61640, rel=0.01)  # ISA at 4000 m
    assert set(d.flightmode_b.unique()) >= {10}  # AUTO


def test_position_from_the_ekf_origin_matches_the_global_position(record, fl):
    """LOCAL_POSITION_NED and GLOBAL_POSITION_INT sent together agree about the origin."""
    import pandas as pd
    from geometry import GPS

    f = record.frames()
    m = pd.merge_asof(f["GLOBAL_POSITION_INT"], f["LOCAL_POSITION_NED"], on="t", tolerance=0.01, suffixes=("", "_l"))
    m = m.dropna(subset=["x"])
    p = GPS(m.lat / 1e7, m.lon / 1e7, m.alt / 1e3) - fl.origin.pos
    assert len(m) > 100
    assert np.abs(p.x - m.x).max() < 2 and np.abs(p.y - m.y).max() < 2 and np.abs(p.z - m.z).max() < 2


def test_untimed_messages_are_put_on_the_boot_time(record, fl):
    """VFR_HUD carries no time: its groundspeed matches the timed velocity at the boot time it is given."""
    f = record.frames()
    v = f["VFR_HUD"]
    g = f["GLOBAL_POSITION_INT"]
    vg = np.interp(v.t, g.t, np.hypot(g.vx, g.vy) / 100)
    flying = vg > 10
    assert np.median(np.abs(v.groundspeed[flying] - vg[flying])) < 0.3


def test_wind_is_the_air_velocity(fl):
    """SITL's wind blows from the west at 5 m/s: towards the east."""
    d = fl.data[fl.data.time_flight > fl.data.time_flight.iloc[-1] - 60]
    assert d.wind_E.mean() == approx(5.0, abs=0.7) and abs(d.wind_N.mean()) < 0.7


def test_from_tlog_and_growing(record):
    assert Flight.from_tlog(TLOG).duration == approx(record.flight().duration)
    part = MavlinkRecord(EXTRA)
    msgs = _messages()
    for m in msgs[: len(msgs) // 2]:
        part.add(m)
    f1 = part.flight()
    for m in msgs[len(msgs) // 2 :]:
        part.add(m)
    assert 0.3 < f1.duration / part.flight().duration < 0.7


def test_a_recording_without_the_parameters_or_mission():
    """The ground station had them already when the recording started."""
    part = MavlinkRecord(EXTRA)
    for m in _messages():
        if m.get_type() not in ("PARAM_VALUE", "MISSION_ITEM_INT", "MISSION_ITEM", "MISSION_COUNT"):
            part.add(m)
    fl = part.flight()
    assert fl.duration > 100 and len(fl.parameters) == 0


def test_a_reboot_starts_the_record_again():
    rec = MavlinkRecord()
    msgs = _messages()
    for m in msgs:
        rec.add(m)
    n = len(rec)
    late = [m for m in msgs if m.get_type() == "ATTITUDE"][: n // 4]
    for m in late:  # the same early boot times again
        rec.add(m)
    assert len(rec) == len(late)


def test_the_listener_keeps_what_arrives_over_udp(tmp_path):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    tlog = tmp_path / "copy.tlog"
    with MavlinkListener(f"udpin:127.0.0.1:{port}", tlog=tlog) as lis:
        out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for m in _messages()[:3000]:
            out.sendto(bytes(m.get_msgbuf()), ("127.0.0.1", port))
        t0 = time.time()
        while len(lis.record) < 30 and time.time() - t0 < 5:
            time.sleep(0.1)
        fl = lis.flight()
    assert len(fl.data) >= 30 and lis.record.sysid == 1
    assert MavlinkRecord.read_tlog(tlog).n_messages == lis.record.n_messages
