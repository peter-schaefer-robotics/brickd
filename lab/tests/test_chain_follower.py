import json

import numpy as np
import pytest

from src.chain.follower import REG, ArmFault, Calibration, FeetechBus, FollowerArm, Units, translate_ticks
from src.common import ROOT

CAL_OLD = ROOT / "configs/calibration/follower_arm_2026-12-05.json"
CAL_1412 = ROOT / "configs/calibration/follower_arm_2026-12-05_1412.json"


def enc(name, v):
    from src.chain.follower import SIGN_BIT
    b = SIGN_BIT.get(name)
    return (abs(v) | (1 << b)) if (b is not None and v < 0) else v


class FakeServos:
    """Six STS3215 servos behind a fake serial port (protocol 0): ping, read, write, sync write, sync read."""

    def __init__(self, cal: Calibration, sync_read=True):
        self.mem = {i: {} for i in range(1, 7)}
        for k, i in enumerate(range(1, 7)):
            m = self.mem[i]
            m["homing"], m["position"], m["goal"] = int(cal.homing[k]), 2047, 2047
            m["torque"], m["torque_limit"], m["load"], m["temperature"], m["voltage"] = 0, 1000, -35 if i == 6 else 3, 31, 121
            m["min_limit"], m["max_limit"] = int(cal.lo[k]), int(cal.hi[k])
        self.out, self.sync_read_ok, self.dead = b"", sync_read, set()
        self.writes = []

    def _status(self, sid, params=b""):
        body = [sid, len(params) + 2, 0, *params]
        return bytes([0xFF, 0xFF, *body, (~sum(body)) & 0xFF])

    def _reg(self, addr):
        return next(k for k, (a, n) in REG.items() if a == addr)

    def _bytes(self, sid, addr, n):
        name = self._reg(addr)
        v = enc(name, self.mem[sid][name])
        return bytes([v & 0xFF, (v >> 8) & 0xFF]) if n == 2 else bytes([v & 0xFF])

    def reset_input_buffer(self):
        self.out = b""

    def write(self, pkt):
        sid, inst, params = pkt[2], pkt[4], list(pkt[5:-1])
        if inst == 0x01 and sid not in self.dead:
            self.out += self._status(sid)
        elif inst == 0x02 and sid not in self.dead:
            self.out += self._status(sid, self._bytes(sid, params[0], params[1]))
        elif inst == 0x03 and sid not in self.dead:
            name, n = self._reg(params[0]), REG[self._reg(params[0])][1]
            self.mem[sid][name] = params[1] | (params[2] << 8) if n == 2 else params[1]
            self.out += self._status(sid)
        elif inst == 0x83:
            name, n = self._reg(params[0]), params[1]
            rest = params[2:]
            for j in range(0, len(rest), n + 1):
                s = rest[j]
                self.mem[s][name] = rest[j + 1] | (rest[j + 2] << 8) if n == 2 else rest[j + 1]
                if name == "goal" and self.mem[s]["torque"]:
                    self.mem[s]["position"] = self.mem[s]["goal"]
            self.writes.append((name, rest))
        elif inst == 0x82 and self.sync_read_ok:
            for s in params[2:]:
                if s not in self.dead:
                    self.out += self._status(s, self._bytes(s, params[0], params[1]))

    def read(self, n):
        r, self.out = self.out[:n], self.out[n:]
        return r

    def close(self):
        pass


def arm_with(cal, fake_cal=None, **kw):
    fake = FakeServos(fake_cal or cal, **{k: v for k, v in kw.items() if k == "sync_read"})
    return FollowerArm(cal, bus=FeetechBus("fake", ser=fake)), fake


def test_calibration_check_passes_and_refuses():
    cal = Calibration.load(CAL_1412)
    arm, _ = arm_with(cal)
    assert arm.calibration_ok and not arm.armed
    stale, _ = arm_with(Calibration.load(CAL_OLD), fake_cal=cal)      # EEPROM holds 14:12, file is the old one
    assert not stale.calibration_ok and "wrist_roll 1217 vs 183" in stale.calibration_report
    with pytest.raises(ArmFault):
        stale.arm()


def test_dry_run_never_moves_and_arming_holds_position():
    cal = Calibration.load(CAL_1412)
    arm, fake = arm_with(cal)
    start = arm.read()
    arm.write(start + 20)
    assert not any(w[0] == "goal" for w in fake.writes)                # DRY RUN: nothing sent
    arm.arm()
    assert all(fake.mem[i]["torque"] == 1 for i in range(1, 7)) and fake.mem[1]["torque_limit"] == 500
    assert np.allclose(arm.read(), start, atol=0.1)                     # goal = present position: no jump
    target = start.copy()
    target[0] += 10
    arm.write(target)
    assert np.allclose(arm.read(), target, atol=0.1)
    arm.torque_off()
    assert all(fake.mem[i]["torque"] == 0 for i in range(1, 7)) and not arm.armed


def test_sync_read_fallback_and_lost_servo_switches_torque_off():
    cal = Calibration.load(CAL_1412)
    arm, fake = arm_with(cal, sync_read=False)
    assert np.isfinite(arm.read()).all() and not arm.bus._sync_read_ok
    arm.arm()
    fake.dead.add(3)
    for _ in range(2):
        arm.read()
    with pytest.raises(ArmFault):
        arm.read()
    assert all(fake.mem[i]["torque"] == 0 for i in (1, 2, 4, 5, 6))


def test_status_decodes_load_and_voltage():
    arm, _ = arm_with(Calibration.load(CAL_1412))
    st = arm.status()
    assert st["load"][5] == -3.5 and st["voltage"][0] == 12.1 and st["temperature"][0] == 31


def test_translation_between_calibrations_matches_the_recordings():
    old, new = Calibration.load(CAL_OLD), Calibration.load(CAL_1412)
    u = Units(new, old)
    # same physical pose, wrist_roll at the old calibration's middle: reads ~54 units lower under 14:12
    pose_old = np.array([0, 0, 0, 0, 0.5, 20], np.float32)
    pose_new = u.to_arm(pose_old)
    assert -60 < pose_new[4] - pose_old[4] < -48
    assert np.allclose(u.to_policy(pose_new), pose_old, atol=0.05)     # round trip
    assert np.allclose(translate_ticks(translate_ticks([100, 2000, 3000, 4000, 50, 2500], new, old), old, new),
                       [100, 2000, 3000, 4000, 50, 2500])
    chunk = np.stack([pose_old, pose_old + 1])
    assert u.to_arm(chunk).shape == (2, 6)
    assert Units(new, new).same and np.array_equal(Units(new, new).to_arm(pose_new), pose_new)


def test_teleop_slews_follower_toward_leader_and_stops_on_lost_leader():
    import time
    from src.chain.follower import Teleop
    cal, lcal = Calibration.load(CAL_1412), Calibration.load(ROOT / "configs/calibration/leader_arm_2026-12-05_1412.json")
    arm, fake = arm_with(cal)
    lead_fake = FakeServos(lcal)
    for i in range(1, 7):
        lead_fake.mem[i]["position"] = 2300
    tele = Teleop(arm, lcal, bus=FeetechBus("lead", ser=lead_fake), max_step_deg=3.0, hz=200)
    with pytest.raises(ArmFault):
        tele.start()                                   # follower torque off
    arm.arm()
    start = arm.read()
    tele.start()
    time.sleep(0.4)
    goal = lcal.m100_from_ticks(np.full(6, 2300.0))
    assert np.allclose(arm.last_cmd, goal, atol=0.6)  # arrived, gradually
    assert all(lead_fake.mem[i]["torque"] == 0 for i in range(1, 7))
    lead_fake.dead.update(range(1, 7))
    time.sleep(0.2)
    assert not tele.on and "not answering" in tele.error


def test_restart_with_torque_on_keeps_holding():
    cal = Calibration.load(CAL_1412)
    fake = FakeServos(cal)
    for i in range(1, 7):
        fake.mem[i]["torque"], fake.mem[i]["position"], fake.mem[i]["goal"] = 1, 2100, 2100
    arm = FollowerArm(cal, bus=FeetechBus("fake", ser=fake))
    assert arm.armed and all(fake.mem[i]["torque"] == 1 for i in range(1, 7))
    assert all(fake.mem[i]["goal"] == 2100 for i in range(1, 7))
