"""IK + VLA fusion (src/chain/fusion.py): the twin is built from a tracked table, an IK rehearsal picks and places
there, a pushed brick vetoes an attempt, approve mode waits for the operator, and real <-> twin joints round-trip."""
import threading
import time

import numpy as np
import pytest

from src.chain.fusion import Fusion, Stop, spec_from_world

WORLD = {"bricks": [
    {"name": "brick_1", "kind": "brick_2x4", "color_name": "green", "pos": [0.22, 0.02, 0.0096], "quat": [0.92, 0, 0, 0.38]},
    {"name": "brick_2", "kind": "brick_2x2", "color_name": "red", "pos": [0.26, -0.06, 0.0096], "quat": [1, 0, 0, 0]},
    {"name": "brick_3", "kind": "brick", "color_name": "cyan", "pos": [0.18, 0.09, 0.0096], "quat": [1, 0, 0, 0]},
    {"name": "brick_4", "kind": "brick_2x2", "color_name": "blue", "pos": [0.30, 0.10, 0.05], "held": True}],
    "bins": [{"name": "bin_blue", "pos": [0.20, -0.17, 0.0], "radius": 0.095}]}
TASK = {"brick": "B1", "brick_source": "brick_1", "brick_xyz": [0.22, 0.02, 0.0096], "goal": "G1",
        "goal_xyz": [0.20, -0.17, 0.0]}
Q_PICK = np.array([-0.04, -1.6, 1.5, 1.1, 0.0, 0.0])       # about the recorded PICK start pose


def test_spec_from_world_maps_kinds_colours_and_skips_held():
    spec, bricks, bins = spec_from_world(WORLD)
    assert [b["name"] for b in bricks] == ["brick_1", "brick_2", "brick_3"]       # the held brick is left out
    assert [b["kind"] for b in spec["bricks"]] == ["brick_2x4", "brick_2x2", "brick_2x2"]   # unknown "brick" -> 2x2
    assert [b["color_name"] for b in bricks] == ["green", "red", "cyan"]
    assert spec["bricks"][0]["yaw"] == pytest.approx(2 * np.arctan2(0.38, 0.92), abs=0.01)
    assert spec["bins"][0]["radius"] == pytest.approx(0.091) and spec["bins"][0]["rim"] == pytest.approx(0.024)


def test_ik_rehearsal_picks_and_places_in_the_twin():
    f = Fusion()
    f.configure({"twin_profile": "nominal"})     # plumbing test: no injected servo error (the default is full_dr)
    assert f.twin.profile == "nominal"
    plan = f.rehearse_pick(WORLD, Q_PICK, TASK)
    assert plan.ok, plan.detail
    a = plan.attempt
    assert a.strategy == "ik" and a.status == "reached" and a.lift_mm > 25 and not a.knocked
    assert len(plan.q) == a.steps + 12 and plan.q.shape[1] == 6 and a.frames
    assert f.sheet(a)[:2] == b"\xff\xd8"
    place = f.rehearse_place(TASK)
    assert place.ok, place.detail
    assert [x["phase"] for x in f.to_json()["attempts"]] == ["place", "pick"]


def test_a_pushed_brick_vetoes_the_attempt():
    f = Fusion()
    f.twin.build(WORLD, Q_PICK)
    e = f.twin.env
    adr = e.model.jnt_qposadr[e.model.joint("brick_1_free").id]       # twin body of brick_2
    e.data.qpos[adr] += 0.05
    import mujoco as mj
    mj.mj_forward(e.model, e.data)
    a = f._new("pick", "ik", TASK)
    f._judge(a, "brick_0")
    assert "brick_2" in a.veto and a.knocked


def test_approve_mode_waits_for_the_operator():
    stop = {"now": False}
    f = Fusion(should_stop=lambda: stop["now"], mode="approve")
    a = f._new("pick", "ik", TASK)
    threading.Timer(0.3, lambda: f.decide(a.id, True)).start()
    assert f.wait_approval(a) and a.status == "approved" and f.pending is None
    b = f._new("pick", "ik", TASK)
    threading.Timer(0.3, lambda: f.decide(None, False)).start()
    assert not f.wait_approval(b) and b.status == "rejected"
    c = f._new("pick", "ik", TASK)
    threading.Timer(0.3, lambda: stop.update(now=True)).start()
    with pytest.raises(Stop):
        f.wait_approval(c)
    with pytest.raises(ValueError):
        f.decide(None, True)                       # nothing waiting


def test_real_and_twin_joints_round_trip_and_the_gripper_closes():
    from src.chain.rig_real import Kinematics, RealRig

    class Rig:
        kin = Kinematics()
        _grip_units = RealRig._grip_units
        twin_q = RealRig.twin_q
        twin_m100 = RealRig.twin_m100
    r = Rig()
    m = np.array([-2.45, -97.16, 99.18, 70.39, 0.91, 12.8], np.float32)
    assert np.allclose(r.twin_m100(r.twin_q(m)), m, atol=0.05)
    q = r.twin_q(m)
    q[5] = -0.13                                   # the twin's closed gripper
    assert r.twin_m100(q)[5] < 2.0                 # -> the real arm squeezes (holds a brick at ~13)
    q[5] = 0.45                                    # the twin's grasp opening
    assert 15 < r.twin_m100(q)[5] < 30
