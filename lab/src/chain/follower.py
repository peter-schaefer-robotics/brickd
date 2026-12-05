"""The SO-101 follower arm for the chain: Feetech STS3215 servos on one serial bus, no LeRobot needed.

    arm = FollowerArm(Calibration.load(CALIB_1412))          # opens the port by serial number, checks the EEPROM
    arm.status()                                              # positions, load, temperature, voltage, calibration check
    arm.arm()                                                 # torque on, goal = present position (no jump)
    arm.write(m100)                                           # goal positions in RANGE_M100_100 (sync write, one packet)
    arm.torque_off()

Safety, in this order:
  * DRY RUN by default: `write` only records the command until `arm()` was called.
  * `arm()` refuses when the servos' EEPROM homing offsets differ from the calibration file (the 14:12 recalibration
    moved wrist_roll by ~91°; a stale file would twist the wrist), unless `force=True`.
  * Torque limit (RAM register, default 50 %), goal = present position before torque on.
  * Three failed reads in a row switch the torque off and raise `ArmFault`.

Registers (STS/SMS series, as LeRobot's Feetech tables): Homing_Offset 31 (sign-magnitude, bit 11), Min/Max_Position
_Limit 9/11, Torque_Enable 40, Goal_Position 42, Torque_Limit 48, Present_Position 56 (bit 15), Present_Load 60 (bit 10,
0.1 % of max), Present_Voltage 62 (0.1 V), Present_Temperature 63 (°C), Moving 66, Present_Current 69.

Calibrations: a policy trained under another follower calibration (everything before 14:12 used
follower_arm_2026-12-05.json) gets its state and actions translated through raw encoder counts:
`present_b = (present_a + homing_a - homing_b) mod 4096`, which needs no recalibration (owner decision D10). The sign
matches the recordings: NoDepth_1705 (14:12) rest-pose wrist_roll reads ~50 units below Build-68; this predicts -54.
"""
from __future__ import annotations

import glob
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
FOLLOWER_SERIAL = "5C94084974"
LEADER_SERIAL = "5C94082140"

REG = {"min_limit": (9, 2), "max_limit": (11, 2), "homing": (31, 2), "torque": (40, 1), "goal": (42, 2),
       "torque_limit": (48, 2), "position": (56, 2), "load": (60, 2), "voltage": (62, 1), "temperature": (63, 1),
       "moving": (66, 1), "current": (69, 2)}
SIGN_BIT = {"homing": 11, "position": 15, "load": 10, "current": 15}


class ArmFault(RuntimeError):
    pass


def _decode(name: str, v: int) -> int:
    b = SIGN_BIT.get(name)
    if b is not None and v & (1 << b):
        return -(v & ((1 << b) - 1))
    return v


# ------------------------------------------------------------------------------------------------ calibration
@dataclass
class Calibration:
    path: Path
    homing: np.ndarray            # (6,) ticks
    lo: np.ndarray                # (6,) range_min ticks
    hi: np.ndarray                # (6,) range_max ticks
    ids: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6])

    @classmethod
    def load(cls, path) -> "Calibration":
        c = json.loads(Path(path).read_text())
        c = c.get("calibration", c)
        return cls(Path(path), np.array([float(c[j]["homing_offset"]) for j in JOINTS]),
                   np.array([float(c[j]["range_min"]) for j in JOINTS]), np.array([float(c[j]["range_max"]) for j in JOINTS]),
                   [int(c[j].get("id", i + 1)) for i, j in enumerate(JOINTS)])

    def m100_from_ticks(self, ticks) -> np.ndarray:
        t = np.asarray(ticks, float)
        body = (t[:5] - self.lo[:5]) / (self.hi[:5] - self.lo[:5]) * 200.0 - 100.0
        return np.append(body, (t[5] - self.lo[5]) / (self.hi[5] - self.lo[5]) * 100.0).astype(np.float32)

    def ticks_from_m100(self, m100, clip: bool = True) -> np.ndarray:
        a = np.asarray(m100, float)
        t = np.append((a[:5] + 100.0) / 200.0 * (self.hi[:5] - self.lo[:5]) + self.lo[:5],
                      a[5] / 100.0 * (self.hi[5] - self.lo[5]) + self.lo[5])
        return np.clip(t, self.lo, self.hi) if clip else t


def translate_ticks(ticks, src: Calibration, dst: Calibration) -> np.ndarray:
    """Present position under calibration `src` -> the same physical pose under `dst` (raw = present + homing)."""
    return np.mod(np.asarray(ticks, float) + src.homing - dst.homing, 4096.0)


class Units:
    """m100 of the arm's calibration <-> m100 of a policy's calibration (identity when they are the same file)."""

    def __init__(self, arm: Calibration, policy: Calibration | None):
        self.arm, self.pol = arm, policy
        self.same = policy is None or (np.array_equal(arm.homing, policy.homing) and np.array_equal(arm.lo, policy.lo)
                                       and np.array_equal(arm.hi, policy.hi))

    def to_policy(self, m100_arm) -> np.ndarray:
        if self.same:
            return np.asarray(m100_arm, np.float32)
        return self.pol.m100_from_ticks(translate_ticks(self.arm.ticks_from_m100(m100_arm, clip=False), self.arm, self.pol))

    def to_arm(self, m100_pol) -> np.ndarray:
        a = np.asarray(m100_pol, np.float32)
        if self.same:
            return a.reshape(-1, 6) if a.ndim > 1 else a
        rows = np.atleast_2d(a)
        out = np.array([self.arm.m100_from_ticks(translate_ticks(self.pol.ticks_from_m100(r, clip=False), self.pol, self.arm))
                        for r in rows], np.float32)
        return out if a.ndim > 1 else out[0]


# ---------------------------------------------------------------------------------------------- serial protocol
class FeetechBus:
    """Feetech SCS/STS protocol 0 over pyserial: read, write, sync write, sync read (with per-servo fallback)."""

    def __init__(self, port: str, baud: int = 1_000_000, ser=None):
        if ser is None:
            import serial
            ser = serial.Serial(port, baudrate=baud, timeout=0.02)
        self.ser, self.port = ser, port
        self.lock = threading.Lock()
        self._sync_read_ok = True

    @staticmethod
    def packet(sid: int, inst: int, params) -> bytes:
        body = [sid, len(params) + 2, inst, *params]
        return bytes([0xFF, 0xFF, *body, (~sum(body)) & 0xFF])

    def _read_status(self, n_params: int) -> tuple[int, bytes] | None:
        resp = self.ser.read(6 + n_params)
        if len(resp) < 6 + n_params or resp[0] != 0xFF or resp[1] != 0xFF:
            return None
        if ((~sum(resp[2:5 + n_params])) & 0xFF) != resp[5 + n_params]:
            return None
        return resp[2], resp[5:5 + n_params]

    def txrx(self, sid: int, inst: int, params, n_reply: int) -> bytes | None:
        with self.lock:
            self.ser.reset_input_buffer()
            self.ser.write(self.packet(sid, inst, params))
            st = self._read_status(n_reply)
        return None if st is None or st[0] != sid else st[1]

    def ping(self, sid: int) -> bool:
        return self.txrx(sid, 0x01, [], 0) is not None

    def read(self, sid: int, name: str, tries: int = 3) -> int | None:
        addr, n = REG[name]
        for _ in range(tries):
            raw = self.txrx(sid, 0x02, [addr, n], n)
            if raw is not None:
                return _decode(name, raw[0] | (raw[1] << 8) if n == 2 else raw[0])
            time.sleep(0.002)
        return None

    def write(self, sid: int, name: str, value: int) -> None:
        addr, n = REG[name]
        v = int(value)
        data = [v & 0xFF, (v >> 8) & 0xFF] if n == 2 else [v & 0xFF]
        self.txrx(sid, 0x03, [addr, *data], 0)

    def sync_write(self, ids, name: str, values) -> None:
        """One broadcast packet for all servos (no reply)."""
        addr, n = REG[name]
        params = [addr, n]
        for sid, v in zip(ids, values):
            v = int(v)
            params += [sid, v & 0xFF, (v >> 8) & 0xFF] if n == 2 else [sid, v & 0xFF]
        with self.lock:
            self.ser.write(self.packet(0xFE, 0x83, params))

    def sync_read(self, ids, name: str) -> list[int | None]:
        addr, n = REG[name]
        if self._sync_read_ok:
            with self.lock:
                self.ser.reset_input_buffer()
                self.ser.write(self.packet(0xFE, 0x82, [addr, n, *ids]))
                out = {}
                for _ in ids:
                    st = self._read_status(n)
                    if st is None:
                        break
                    out[st[0]] = _decode(name, st[1][0] | (st[1][1] << 8) if n == 2 else st[1][0])
            if len(out) == len(ids):
                return [out[i] for i in ids]
            if not out:
                self._sync_read_ok = False          # firmware without sync read: per-servo reads from now on
        return [self.read(i, name) for i in ids]

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass


def find_port(serial_hint: str = FOLLOWER_SERIAL, fallback: str = "/dev/ttyACM0") -> str:
    for link in sorted(glob.glob("/dev/serial/by-id/*")):
        if serial_hint in os.path.basename(link):
            return os.path.realpath(link)
    return fallback


# -------------------------------------------------------------------------------------------------- the arm
class FollowerArm:
    """The chain's arm interface (`read`, `write`, `last_cmd`, `armed`, `torque_off`) on the real follower."""

    def __init__(self, calib: Calibration, port: str | None = None, *, torque_pct: int = 50, bus: FeetechBus | None = None):
        self.cal, self.torque_pct = calib, torque_pct
        self.bus = bus or FeetechBus(port or find_port())
        self.ids = calib.ids
        missing = [i for i in self.ids if not self.bus.ping(i)]
        if missing:
            raise ArmFault(f"servos {missing} do not answer on {self.bus.port} (power? cable? another program holding the port?)")
        self.armed = False
        self._fails = 0
        self.eeprom = self._read_eeprom()
        self.calibration_ok, self.calibration_report = self._check_calibration()
        # A restart while the arm holds a pose must not drop it: if the servos already have torque, keep it and
        # hold the present position (goal = present). Otherwise leave torque off (DRY RUN).
        on = [self.bus.read(i, "torque") for i in self.ids]
        self.last_cmd = self.read()
        if all(v == 1 for v in on) and self.calibration_ok:
            self.bus.sync_write(self.ids, "goal", np.round(self.cal.ticks_from_m100(self.last_cmd)).astype(int))
            self.armed = True
        else:
            self.bus.sync_write(self.ids, "torque", [0] * 6)
        self.last_read_s = time.monotonic()

    # ---- checks -----------------------------------------------------------------------------------------
    def _read_eeprom(self) -> dict:
        return {k: np.array([np.nan if (v := self.bus.read(i, k)) is None else v for i in self.ids], dtype=float)
                for k in ("homing", "min_limit", "max_limit")}

    def _check_calibration(self) -> tuple[bool, str]:
        h = self.eeprom["homing"]
        if np.isnan(h).any():
            return False, "could not read the homing offsets"
        diff = h - self.cal.homing
        bad = [f"{JOINTS[k]} {int(h[k])} vs {int(self.cal.homing[k])}" for k in range(6) if abs(diff[k]) > 2]
        if bad:
            return False, f"EEPROM homing offsets differ from {self.cal.path.name}: " + ", ".join(bad)
        return True, f"EEPROM homing offsets match {self.cal.path.name}"

    # ---- arm interface ----------------------------------------------------------------------------------
    def read_ticks(self) -> np.ndarray:
        vals = self.bus.sync_read(self.ids, "position")
        if any(v is None for v in vals):
            self._fails += 1
            if self._fails >= 3:
                self.torque_off()
                raise ArmFault(f"lost contact with servos {[i for i, v in zip(self.ids, vals) if v is None]}: torque OFF")
            return self.cal.ticks_from_m100(self.last_cmd)
        self._fails = 0
        self.last_read_s = time.monotonic()
        return np.array(vals, float)

    def read(self) -> np.ndarray:
        return self.cal.m100_from_ticks(self.read_ticks())

    def write(self, m100) -> None:
        self.last_cmd = np.asarray(m100, np.float32).copy()
        if self.armed:
            self.bus.sync_write(self.ids, "goal", np.round(self.cal.ticks_from_m100(m100)).astype(int))

    def arm(self, force: bool = False) -> None:
        if not self.calibration_ok and not force:
            raise ArmFault(self.calibration_report + " — refusing torque (use the matching calibration file)")
        present = self.read_ticks()
        self.bus.sync_write(self.ids, "goal", np.round(present).astype(int))
        lim = int(np.clip(round(self.torque_pct * 10), 100, 1000))
        for i in self.ids:
            self.bus.write(i, "torque_limit", lim)
        self.bus.sync_write(self.ids, "torque", [1] * 6)
        self.last_cmd = self.cal.m100_from_ticks(present)
        self.armed = True

    def torque_off(self) -> None:
        self.armed = False
        try:
            self.bus.sync_write(self.ids, "torque", [0] * 6)
            for i in self.ids:                       # and once more servo by servo, in case the broadcast was lost
                self.bus.write(i, "torque", 0)
        except Exception:
            pass

    def gripper_load(self) -> float | None:
        v = self.bus.read(self.ids[5], "load", tries=1)
        return None if v is None else v / 10.0      # % of max torque, signed

    def status(self) -> dict:
        s = {"port": self.bus.port, "armed": self.armed, "calibration_ok": self.calibration_ok,
             "calibration": self.calibration_report, "torque_pct": self.torque_pct}
        for k in ("load", "temperature", "voltage"):
            vals = self.bus.sync_read(self.ids, k)
            s[k] = [None if v is None else (v / 10.0 if k in ("load", "voltage") else v) for v in vals]
        return s

    def close(self):
        self.torque_off()
        self.bus.close()


# ------------------------------------------------------------------------------------------------- teleop
class Teleop:
    """Manual takeover: the leader arm drives the follower (both in RANGE_M100_100, as Studio and LeRobot map them).
    The follower is slewed toward the leader at most `max_step_deg` per 30 Hz step, so switching on while the arms
    disagree moves the follower smoothly instead of snapping. The leader's torque stays off (it is moved by hand)."""

    def __init__(self, follower: FollowerArm, leader_calib: Calibration, port: str | None = None,
                 max_step_deg: float = 3.0, hz: float = 30.0, bus: FeetechBus | None = None):
        self.f, self.cal = follower, leader_calib
        self.bus = bus or FeetechBus(port or find_port(LEADER_SERIAL, "/dev/ttyACM1"))
        missing = [i for i in leader_calib.ids if not self.bus.ping(i)]
        if missing:
            raise ArmFault(f"leader servos {missing} do not answer on {self.bus.port}")
        self.bus.sync_write(leader_calib.ids, "torque", [0] * 6)
        span = (self.f.cal.hi - self.f.cal.lo) * 360.0 / 4096.0
        self.max_step = max_step_deg * np.append(200.0 / span[:5], 100.0 / span[5])
        self.period, self.on, self.error = 1.0 / hz, False, ""
        self._thread = None
        self.leader_m100 = None

    def read_leader(self) -> np.ndarray | None:
        vals = self.bus.sync_read(self.cal.ids, "position")
        if any(v is None for v in vals):
            return None
        self.leader_m100 = self.cal.m100_from_ticks(np.array(vals, float))
        return self.leader_m100

    def start(self):
        if self.on:
            return
        if not self.f.armed:
            raise ArmFault("teleop needs follower torque on (Torque ON first)")
        self.on, self.error = True, ""
        self._thread = threading.Thread(target=self._loop, daemon=True, name="teleop")
        self._thread.start()

    def stop(self):
        self.on = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _loop(self):
        misses = 0
        while self.on:
            t0 = time.monotonic()
            lead = self.read_leader()
            if lead is None:
                misses += 1
                if misses >= 5:
                    self.error, self.on = "leader arm not answering: teleop stopped (follower holds)", False
                    break
            else:
                misses = 0
                cur = self.f.last_cmd.astype(np.float64)
                self.f.write(cur + np.clip(lead - cur, -self.max_step, self.max_step))
            time.sleep(max(0.0, self.period - (time.monotonic() - t0)))

    def close(self):
        self.stop()
        self.bus.close()
