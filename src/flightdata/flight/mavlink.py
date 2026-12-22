"""MAVLink telemetry into a `Flight`: Mission Planner `.tlog` files and a live
stream (UDP from Mission Planner's MAVLink mirror, SITL or MAVProxy).

Telemetry carries fewer signals than a DataFlash log, at the rates the ground
station asked for (typically 1-10 Hz), so a `Flight` made from it has fewer
columns and coarser time steps than `Flight.from_log` gives. What it can have:

| Message | Columns |
| --- | --- |
| ATTITUDE | attitude_roll/pitch/yaw, axisrate_roll/pitch/yaw (the base time) |
| GLOBAL_POSITION_INT | pos_latitude/longitude/altitude (AMSL), velocity_N/E/D |
| LOCAL_POSITION_NED | position_N/E/D (from the EKF origin) |
| GPS_RAW_INT | gps_latitude/longitude/altitude, gps_satellites, gps_hdop |
| VFR_HUD | air_speed (ArduPilot's airspeed estimate, EAS) |
| SCALED_PRESSURE(2) | air_pressure (Pa), air_temperature (degC), instances 0 and 1 |
| WIND (ardupilotmega) | wind_N, wind_E (the air's velocity, m/s) |
| BATTERY_STATUS | battery_voltage/current/totalcurrent/totalenergy, one instance per id |
| SYS_STATUS | battery_voltage, battery_current (when there is no BATTERY_STATUS) |
| RAW_IMU | acceleration_x/y/z (m/s^2) |
| RC_CHANNELS, SERVO_OUTPUT_RAW | rcin_cN, rcout_cN |
| HEARTBEAT | flightmode_a, flightmode_b (the custom mode) |

Any other field can be added as a column with `extra` ({message: {column:
field}}, the raw field value), as `Flight.from_log` takes extra log messages.

Times: `time_flight` is the vehicle's time since boot (s), as in a DataFlash
log, from the messages that carry it (time_boot_ms, or time_usec where that is
the boot time). Messages without a time are put at the boot time of their
arrival: the arrival time (the tlog's timestamp, or the clock when listening)
less the smoothed offset between arrival and boot time of the timed messages
around them. `time_actual` is the UTC time (s since the epoch) from SYSTEM_TIME
where the vehicle has GPS time, otherwise the arrival clock.

Messages are taken from one vehicle: the first system that sends a HEARTBEAT
from an autopilot (not a ground station), or a message from an autopilot's
component (component 1, not system 255). Each message type is kept in its own
table; `flight()` puts them on the ATTITUDE times (nearest sample within a
tolerance of about one and a half of the slower sample interval; flight mode
and mission item hold their last value). A reboot of the vehicle (its boot time
going back) starts the record again.

The parameters (PARAM_VALUE) and the mission (MISSION_ITEM_INT) are kept when
they pass by: in a Mission Planner tlog they are there from its download on
connecting. Nothing here sends anything to the vehicle.
"""

from __future__ import annotations

import struct
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from geometry import GPS, Point

from flightdata.origin import Origin

G = 9.80665

# Raw fields kept per message type, and whether its time field is the boot time
TIME_BOOT_MS = "time_boot_ms"
TIME_USEC = "time_usec"  # boot time in ArduPilot for these types
MESSAGES: dict[str, tuple[str | None, tuple[str, ...]]] = {
    "ATTITUDE": (TIME_BOOT_MS, ("roll", "pitch", "yaw", "rollspeed", "pitchspeed", "yawspeed")),
    "GLOBAL_POSITION_INT": (TIME_BOOT_MS, ("lat", "lon", "alt", "relative_alt", "vx", "vy", "vz", "hdg")),
    "LOCAL_POSITION_NED": (TIME_BOOT_MS, ("x", "y", "z", "vx", "vy", "vz")),
    "GPS_RAW_INT": (None, ("lat", "lon", "alt", "satellites_visible", "eph", "fix_type")),
    "VFR_HUD": (None, ("airspeed", "groundspeed", "heading", "throttle", "alt", "climb")),
    "SCALED_PRESSURE": (TIME_BOOT_MS, ("press_abs", "temperature")),
    "SCALED_PRESSURE2": (TIME_BOOT_MS, ("press_abs", "temperature")),
    "WIND": (None, ("direction", "speed", "speed_z")),
    "SYS_STATUS": (None, ("voltage_battery", "current_battery", "battery_remaining")),
    "BATTERY_STATUS": (None, ("id", "voltage", "current_battery", "current_consumed", "energy_consumed",
                              "battery_remaining")),  # fmt: skip
    "RAW_IMU": (TIME_USEC, ("xacc", "yacc", "zacc", "xgyro", "ygyro", "zgyro")),
    "RC_CHANNELS": (TIME_BOOT_MS, tuple(f"chan{i}_raw" for i in range(1, 19))),
    "SERVO_OUTPUT_RAW": (TIME_USEC, ("port", *(f"servo{i}_raw" for i in range(1, 17)))),
    "HEARTBEAT": (None, ("custom_mode", "base_mode", "system_status")),
    "SYSTEM_TIME": (TIME_BOOT_MS, ("time_unix_usec",)),
    "MISSION_CURRENT": (None, ("seq",)),
    "NAV_CONTROLLER_OUTPUT": (None, ("wp_dist", "alt_error", "aspd_error", "xtrack_error", "target_bearing")),
}
# hold the last value rather than the nearest sample
STEP_TYPES = {"HEARTBEAT", "MISSION_CURRENT"}
# kept outside the tables
OTHER_TYPES = {"PARAM_VALUE", "MISSION_ITEM_INT", "MISSION_ITEM", "MISSION_COUNT", "HOME_POSITION",
               "GPS_GLOBAL_ORIGIN"}  # fmt: skip
MAV_TYPE_GCS, MAV_AUTOPILOT_INVALID, MAV_COMP_ID_AUTOPILOT1 = 6, 8, 1
UINT16_MAX = 65535


class _Table:
    """Rows of one message type: (arrival, boot time or nan, fields...), kept
    as numpy chunks so that a growing record is cheap to read again."""

    def __init__(self, fields: tuple[str, ...]):
        self.fields = fields
        self.pending: list[tuple] = []
        self.chunks: list[np.ndarray] = []

    def add(self, row: tuple):
        self.pending.append(row)
        if len(self.pending) >= 2000:
            self._flush()

    def _flush(self):
        if self.pending:
            self.chunks.append(np.array(self.pending, dtype=float))
            self.pending = []

    def array(self) -> np.ndarray:
        self._flush()
        if not self.chunks:
            return np.empty((0, 2 + len(self.fields)))
        if len(self.chunks) > 1:
            self.chunks = [np.concatenate(self.chunks)]
        return self.chunks[0]

    def __len__(self):
        return sum(len(c) for c in self.chunks) + len(self.pending)


def _battery_voltage(msg) -> float:
    """Pack voltage (mV) from BATTERY_STATUS cells (ArduPilot puts the pack
    voltage in the first cells when it does not monitor cells)."""
    cells = [v for v in msg.voltages if v != UINT16_MAX]
    ext = [v for v in getattr(msg, "voltages_ext", []) or [] if v not in (0, UINT16_MAX)]
    return float(sum(cells) + sum(ext)) if cells else np.nan


@dataclass
class MavlinkRecord:
    """The telemetry of one vehicle, as it arrives. `add` each message (with its
    arrival time), then `flight()` gives the record so far as a `Flight`.

    extra: {message type: {column: field}}, raw fields added as columns; types
    not in MESSAGES are recorded too (they must carry no time, or a
    time_boot_ms).
    """

    extra: dict[str, dict[str, str]] = field(default_factory=dict)
    sysid: int | None = None
    tables: dict[str, _Table] = field(default_factory=dict, repr=False)
    params: list[tuple[float, float, str, float]] = field(default_factory=list, repr=False)
    mission_items: dict[int, dict] = field(default_factory=dict, repr=False)
    mission_count: int | None = None
    home: tuple[float, float, float] | None = None
    ekf_origin: tuple[float, float, float] | None = None
    last_boot: float = -np.inf
    last_arrival: float = np.nan
    n_messages: int = 0

    def __post_init__(self):
        self._fields = {k: v for k, (_, v) in MESSAGES.items()}
        self._time = {k: t for k, (t, _) in MESSAGES.items()}
        for k, cols in self.extra.items():
            fs = tuple(f for f in cols.values() if f not in self._fields.get(k, ()))
            self._fields[k] = self._fields.get(k, ()) + fs
            self._time.setdefault(k, None)
        self.tables = {k: _Table(v) for k, v in self._fields.items()}

    # --- reading messages ---

    def _vehicle(self, msg) -> bool:
        src = msg.get_srcSystem()
        if self.sysid is not None:
            return src == self.sysid
        if msg.get_type() == "HEARTBEAT":
            vehicle = msg.type != MAV_TYPE_GCS and msg.autopilot != MAV_AUTOPILOT_INVALID
        else:  # an autopilot's own component, before its first heartbeat
            vehicle = msg.get_srcComponent() == MAV_COMP_ID_AUTOPILOT1 and src not in (0, 255)
        if vehicle:
            self.sysid = src
        return vehicle

    def add(self, msg, arrival: float | None = None) -> bool:
        """Add a pymavlink message that arrived at `arrival` (s, the tlog
        timestamp or the clock; default the message's own _timestamp). Returns
        whether it was kept."""
        typ = msg.get_type()
        if typ not in self._fields and typ not in OTHER_TYPES:
            return False
        if not self._vehicle(msg):
            return False
        arrival = float(getattr(msg, "_timestamp", np.nan) if arrival is None else arrival)
        self.last_arrival = arrival
        self.n_messages += 1
        if typ in OTHER_TYPES:
            self._other(typ, msg, arrival)
            return True
        tf = self._time[typ]
        boot = np.nan
        if tf == TIME_BOOT_MS:
            boot = msg.time_boot_ms / 1e3
        elif tf == TIME_USEC:
            boot = msg.time_usec / 1e6
        if np.isfinite(boot):
            if boot < self.last_boot - 5.0:
                from loguru import logger

                logger.warning(f"vehicle {self.sysid} rebooted (boot time {self.last_boot:.0f} s to {boot:.0f} s): "
                               "the telemetry record starts again")  # fmt: skip
                self.reset()
            self.last_boot = max(self.last_boot, boot)
        if typ == "BATTERY_STATUS":
            vals = tuple(_battery_voltage(msg) if f == "voltage" else getattr(msg, f) for f in self._fields[typ])
        else:
            vals = tuple(getattr(msg, f) for f in self._fields[typ])
        self.tables[typ].add((arrival, boot, *vals))
        return True

    def _other(self, typ: str, msg, arrival: float):
        if typ == "PARAM_VALUE":
            name = msg.param_id if isinstance(msg.param_id, str) else msg.param_id.decode(errors="ignore")
            self.params.append((arrival, np.nan, name.rstrip("\x00"), float(msg.param_value)))
        elif typ == "MISSION_COUNT":
            if getattr(msg, "mission_type", 0) == 0:
                self.mission_count = int(msg.count)
                self.mission_items = {k: v for k, v in self.mission_items.items() if k < msg.count}
        elif typ in ("MISSION_ITEM_INT", "MISSION_ITEM"):
            if getattr(msg, "mission_type", 0) != 0:
                return
            scale = 1e7 if typ == "MISSION_ITEM_INT" else 1.0
            frame = msg.frame
            if typ == "MISSION_ITEM_INT" and frame in (5, 6, 11):  # the _INT frames carry the same meaning
                frame = {5: 0, 6: 3, 11: 10}[frame]
            self.mission_items[int(msg.seq)] = dict(
                seq=int(msg.seq), command=int(msg.command), frame=int(frame), param1=msg.param1, param2=msg.param2,
                param3=msg.param3, param4=msg.param4, lat=msg.x / scale, lon=msg.y / scale, alt=float(msg.z),
            )  # fmt: skip
        elif typ == "HOME_POSITION":
            self.home = (msg.latitude / 1e7, msg.longitude / 1e7, msg.altitude / 1e3)
        elif typ == "GPS_GLOBAL_ORIGIN":
            self.ekf_origin = (msg.latitude / 1e7, msg.longitude / 1e7, msg.altitude / 1e3)

    def reset(self):
        for t in self.tables.values():
            t.pending, t.chunks = [], []
        self.params = []
        self.last_boot = -np.inf

    def __len__(self) -> int:
        return len(self.tables["ATTITUDE"])

    # --- times ---

    def _offsets(self) -> tuple[np.ndarray, np.ndarray]:
        """Arrival times and the smoothed (arrival - boot) offset of the timed
        messages, for putting untimed ones on the boot time."""
        arr = [self.tables[k].array()[:, :2] for k, tf in self._time.items() if tf is not None]
        a = np.concatenate([x for x in arr if len(x)]) if any(len(x) for x in arr) else np.empty((0, 2))
        a = a[np.isfinite(a).all(axis=1)]
        if len(a) == 0:
            return np.empty(0), np.empty(0)
        a = a[np.argsort(a[:, 0], kind="stable")]
        off = a[:, 0] - a[:, 1]
        # the delivery delay varies; the smallest offset in a window is the least delayed
        n = 25
        off = pd.Series(off).rolling(n, center=True, min_periods=1).min().to_numpy()
        return a[:, 0], off

    def _boot_times(self, typ: str, a: np.ndarray, offsets) -> np.ndarray:
        boot = a[:, 1].copy()
        missing = ~np.isfinite(boot)
        if missing.any():
            arrival, off = offsets
            if len(arrival) == 0:
                return np.full(len(a), np.nan)
            boot[missing] = a[missing, 0] - np.interp(a[missing, 0], arrival, off)
        return boot

    def utc_offset(self) -> float | None:
        """UTC (s since the epoch) less boot time, from SYSTEM_TIME with GPS time."""
        st = self.tables["SYSTEM_TIME"].array()
        if len(st) == 0:
            return None
        ok = (st[:, 2] > 1e15) & np.isfinite(st[:, 1])  # time_unix_usec set (after 2001)
        if not ok.any():
            return None
        return float(np.median(st[ok, 2] / 1e6 - st[ok, 1]))

    # --- the Flight ---

    def frames(self) -> dict[str, pd.DataFrame]:
        """Each message type's samples with their boot time (`t`) and raw fields."""
        offsets = self._offsets()
        out = {}
        for typ, tab in self.tables.items():
            a = tab.array()
            if len(a) == 0:
                continue
            df = pd.DataFrame(a[:, 2:], columns=tab.fields)
            df.insert(0, "t", self._boot_times(typ, a, offsets))
            df.insert(1, "arrival", a[:, 0])
            df = df.dropna(subset=["t"]).sort_values("t", kind="stable")
            out[typ] = df.drop_duplicates("t", keep="last").reset_index(drop=True)
        return out

    def _columns(self, f: dict[str, pd.DataFrame]) -> list[tuple[pd.DataFrame, bool]]:
        """(frame of flight columns with time_flight, step) per source."""
        from .flight import Flight

        out = []

        def add(df, step=False, **cols):
            out.append((Flight.build_cols(time_flight=df.t, **cols), step))

        nan_if = lambda s, bad: s.where(s != bad)  # noqa: E731
        if "ATTITUDE" in f:
            d = f["ATTITUDE"]
            add(d, attitude_roll=d.roll, attitude_pitch=d.pitch, attitude_yaw=d.yaw, axisrate_roll=d.rollspeed,
                axisrate_pitch=d.pitchspeed, axisrate_yaw=d.yawspeed)  # fmt: skip
        if "GLOBAL_POSITION_INT" in f:
            d = f["GLOBAL_POSITION_INT"]
            add(d, pos_latitude=d.lat / 1e7, pos_longitude=d.lon / 1e7, pos_altitude=d.alt / 1e3,
                velocity_N=d.vx / 100, velocity_E=d.vy / 100, velocity_D=d.vz / 100)  # fmt: skip
        if "LOCAL_POSITION_NED" in f:
            d = f["LOCAL_POSITION_NED"]
            add(d, position_N=d.x, position_E=d.y, position_D=d.z)
        if "GPS_RAW_INT" in f:
            d = f["GPS_RAW_INT"]
            d = d[d.fix_type >= 2]
            if len(d):
                add(d, gps_latitude=d.lat / 1e7, gps_longitude=d.lon / 1e7, gps_altitude=d.alt / 1e3,
                    gps_satellites=d.satellites_visible, gps_hdop=nan_if(d.eph, UINT16_MAX) / 100)  # fmt: skip
        if "VFR_HUD" in f:
            d = f["VFR_HUD"]
            add(d, air_speed=d.airspeed)
        for i, typ in enumerate(("SCALED_PRESSURE", "SCALED_PRESSURE2")):
            if typ in f:
                d = f[typ]
                sfx = "" if i == 0 else f"_{i}"
                add(d, **{f"air_pressure{sfx}": d.press_abs * 100, f"air_temperature{sfx}": d.temperature / 100})
        if "WIND" in f:
            d = f["WIND"]
            r = np.radians(d.direction)  # the direction it blows from
            add(d, wind_N=-d.speed * np.cos(r), wind_E=-d.speed * np.sin(r))
        if "BATTERY_STATUS" in f:
            for i, d in f["BATTERY_STATUS"].groupby("id"):
                i = int(i)
                sfx = "" if i == 0 else f"_{i}"
                add(d, **{
                    f"battery_voltage{sfx}": d.voltage / 1000,
                    f"battery_current{sfx}": nan_if(d.current_battery, -1) / 100,
                    f"battery_totalcurrent{sfx}": nan_if(d.current_consumed, -1) / 1000,
                    f"battery_totalenergy{sfx}": nan_if(d.energy_consumed, -1) / 36,  # hJ to Wh
                })  # fmt: skip
        elif "SYS_STATUS" in f:
            d = f["SYS_STATUS"]
            add(d, battery_voltage=nan_if(d.voltage_battery, UINT16_MAX) / 1000,
                battery_current=nan_if(d.current_battery, -1) / 100)  # fmt: skip
        if "RAW_IMU" in f:
            d = f["RAW_IMU"]
            add(d, acceleration_x=d.xacc * G / 1000, acceleration_y=d.yacc * G / 1000, acceleration_z=d.zacc * G / 1000)
        if "RC_CHANNELS" in f:
            d = f["RC_CHANNELS"]
            add(d, **{f"rcin_c{i}": nan_if(d[f"chan{i}_raw"], UINT16_MAX) for i in range(1, 19)})
        if "SERVO_OUTPUT_RAW" in f:
            d = f["SERVO_OUTPUT_RAW"]
            d = d[d.port == 0]
            add(d, **{f"rcout_c{i}": d[f"servo{i}_raw"] for i in range(1, 17)})
        if "HEARTBEAT" in f:
            d = f["HEARTBEAT"]
            add(d, step=True, flightmode_a=d.custom_mode, flightmode_b=d.custom_mode)
        for typ, cols in self.extra.items():
            if typ in f:
                d = f[typ]
                out.append((pd.DataFrame({"time_flight": d.t, **{c: d[fl] for c, fl in cols.items()}}),
                            typ in STEP_TYPES))  # fmt: skip
        return out

    def parameters(self, offsets=None, utc: float | None = None) -> pd.DataFrame:
        from .flight import Flight

        if not self.params:
            # build_cols drops empty columns, so not with it
            p = pd.DataFrame({c: pd.Series(dtype=float) for c in ("time_actual", "time_flight", "parameter", "value")})
            return p.set_index("time_flight", drop=False)
        p = pd.DataFrame(self.params, columns=["arrival", "t", "parameter", "value"])
        arrival, off = self._offsets() if offsets is None else offsets
        p["t"] = p.arrival - np.interp(p.arrival, arrival, off) if len(arrival) else np.nan
        p["t"] = p.t.fillna(0.0)
        df = Flight.build_cols(
            time_actual=p.t + utc if utc is not None else p.arrival,
            time_flight=p.t,
            parameter=p.parameter,
            value=p.value,
        )
        return df.sort_values("time_flight", kind="stable").set_index("time_flight", drop=False)

    @property
    def parameter_values(self) -> dict[str, float]:
        """The last value of each parameter seen."""
        return {name: v for _, _, name, v in self.params}

    @property
    def mission(self) -> pd.DataFrame:
        """The mission items seen (seq, command, frame, param1-4, lat, lon, alt),
        with item 0 home. Complete when `mission_complete`."""
        cols = ["seq", "command", "frame", "param1", "param2", "param3", "param4", "lat", "lon", "alt"]
        if not self.mission_items:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame(sorted(self.mission_items.values(), key=lambda r: r["seq"]))[cols]

    @property
    def mission_complete(self) -> bool:
        return self.mission_count is not None and len(self.mission_items) == self.mission_count

    def origin(self, f: dict[str, pd.DataFrame] | None = None) -> Origin:
        """The EKF origin: GPS_GLOBAL_ORIGIN, or worked back from a position
        and its LOCAL_POSITION_NED, or home, or the first position."""
        if self.ekf_origin is not None:
            return Origin("ekf_origin", GPS(*self.ekf_origin), 0)
        f = self.frames() if f is None else f
        gpi, lpn = f.get("GLOBAL_POSITION_INT"), f.get("LOCAL_POSITION_NED")
        if gpi is not None and lpn is not None and len(gpi) and len(lpn):
            m = pd.merge_asof(gpi, lpn[["t", "x", "y", "z"]], on="t", direction="nearest", tolerance=0.05).dropna(
                subset=["x"]
            )
            if len(m):
                r = m.iloc[len(m) // 2]
                here = GPS(r.lat / 1e7, r.lon / 1e7, r.alt / 1e3)
                return Origin("ekf_origin", here.offset(Point(-r.x, -r.y, -r.z)), 0)
        if self.home is not None:
            return Origin("home", GPS(*self.home), 0)
        if gpi is not None and len(gpi):
            r = gpi.iloc[0]
            return Origin("first_position", GPS(r.lat / 1e7, r.lon / 1e7, r.alt / 1e3), 0)
        return Origin("unknown", GPS(0, 0, 0), 0)

    def flight(self, tolerance: float = 2.0):
        """The record so far as a `Flight`, on the ATTITUDE times (or the
        GLOBAL_POSITION_INT times when there is no ATTITUDE). Other signals are
        taken at the nearest sample within 1.5 times the slower sampling
        interval, at most `tolerance` s; the flight mode and the extra columns of
        STEP_TYPES hold their last value."""
        from .flight import Flight, FlightDataError

        f = self.frames()
        cols = self._columns(f)
        base_i = next((i for i, (c, _) in enumerate(cols) if "attitude_roll" in c or "pos_latitude" in c), None)
        if base_i is None:
            raise FlightDataError("the telemetry has no ATTITUDE or GLOBAL_POSITION_INT messages yet")
        base, _ = cols[base_i]
        dt_base = float(np.median(np.diff(base.time_flight))) if len(base) > 1 else 1.0
        out = base
        for i, (df, step) in enumerate(cols):
            if i == base_i or len(df) == 0:
                continue
            df = df.dropna(subset=["time_flight"])
            if step:
                out = pd.merge_asof(out, df, on="time_flight", direction="backward")
                out[df.columns[1:]] = out[df.columns[1:]].bfill()
            else:
                dt = float(np.median(np.diff(df.time_flight))) if len(df) > 1 else tolerance
                tol = min(1.5 * max(dt, dt_base), tolerance)
                out = pd.merge_asof(out, df, on="time_flight", direction="nearest", tolerance=tol)
        utc = self.utc_offset()
        if utc is not None:
            out.insert(0, "time_actual", out.time_flight + utc)
        else:
            arrival, off = self._offsets()
            out.insert(0, "time_actual", out.time_flight + np.interp(out.time_flight, arrival - off, off)
                       if len(arrival) else np.nan)  # fmt: skip
        origin = self.origin(f)
        if "position_N" not in out and "pos_latitude" in out:
            ok = out.pos_latitude.notna()
            d = GPS(out.pos_latitude[ok], out.pos_longitude[ok], out.pos_altitude[ok]) - origin.pos
            for k, v in (("position_N", d.x), ("position_E", d.y), ("position_D", d.z)):
                out[k] = np.nan
                out.loc[ok, k] = v
        return Flight(out.set_index("time_flight", drop=False), self.parameters(utc=utc), origin, "pos_c0")

    # --- files ---

    @staticmethod
    def read_tlog(path: str | Path, extra: dict[str, dict[str, str]] | None = None, **kwargs) -> MavlinkRecord:
        """Read a .tlog (each message after its 8-byte arrival time in
        microseconds, as Mission Planner and MAVProxy write them)."""
        from pymavlink import mavutil

        rec = MavlinkRecord(extra or {}, **kwargs)
        mlog = mavutil.mavlink_connection(str(path), notimestamps=False, robust_parsing=True)
        types = set(rec._fields) | OTHER_TYPES
        while True:
            msg = mlog.recv_match(type=types)
            if msg is None:
                break
            rec.add(msg)
        return rec


def tlog_bytes(msg, arrival: float) -> bytes:
    """One message as a tlog record: the arrival time (us, big-endian) and the raw message."""
    return struct.pack(">Q", int(arrival * 1e6)) + bytes(msg.get_msgbuf())


class MavlinkListener:
    """Listen to a MAVLink stream in a thread and keep its record.

    device is a pymavlink connection string: "udpin:0.0.0.0:14550" (the
    default) listens for UDP sent to this machine on port 14550, which is where
    Mission Planner's MAVLink mirror (and SITL and MAVProxy outputs) send it.
    Only listens: it never sends to the vehicle. With `tlog`, every message
    received is written there too, so the session can be replayed.
    """

    def __init__(self, device: str = "udpin:0.0.0.0:14550", extra: dict | None = None, tlog: str | Path | None = None,
                 **kwargs):  # fmt: skip
        self.device = device
        self.record = MavlinkRecord(extra or {}, **kwargs)
        self.tlog = Path(tlog) if tlog else None
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.connection = None
        self.error: Exception | None = None

    def start(self) -> MavlinkListener:
        from pymavlink import mavutil

        self.connection = mavutil.mavlink_connection(self.device, robust_parsing=True)
        self._thread = threading.Thread(target=self._run, name="mavlink-listener", daemon=True)
        self._thread.start()
        return self

    def _run(self):
        f = open(self.tlog, "ab") if self.tlog else None
        try:
            while not self._stop.is_set():
                msg = self.connection.recv_match(blocking=True, timeout=0.5)
                if msg is None or msg.get_type() == "BAD_DATA":
                    continue
                now = time.time()
                if f is not None:
                    f.write(tlog_bytes(msg, now))
                with self.lock:
                    self.record.add(msg, now)
        except Exception as e:  # pragma: no cover - reported to the caller
            self.error = e
            raise
        finally:
            if f is not None:
                f.close()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)
        if self.connection is not None:
            self.connection.close()

    def flight(self, **kwargs):
        with self.lock:
            return self.record.flight(**kwargs)

    @property
    def last_message_age(self) -> float:
        """Seconds since the last message from the vehicle (inf before any)."""
        t = self.record.last_arrival
        return time.time() - t if np.isfinite(t) else np.inf

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
