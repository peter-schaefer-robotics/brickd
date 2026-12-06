"""Camera re-base after a knock (src/chain/topcam_recal.py) and the chain's POST /api/recalibrate."""
from __future__ import annotations

import io
import json
import shutil
import threading
import types
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.chain import topcam_recal as R
from src.chain.perception import TopGeometry, view_shift

LAB = Path(__file__).resolve().parents[1]
REF = LAB / "configs/calibration/top_ref_2026-12-05_nodepth.jpg"
CAM3D = LAB / "configs/calibration/top_camera_3d_2026-12-05.json"
# a plausible script map: 1280x720 px -> table m (x forward, y left)
H_MAP = np.array([[0.0, -6.0e-4, 0.45], [-6.0e-4, 0.0, 0.40], [0.0, 0.0, 1.0]])


def knock(deg=2.0, tx=18.0, ty=-11.0):
    """H live -> reference of a camera turned `deg` about the picture centre and shifted (px)."""
    a = np.radians(deg)
    c = np.array([640.0, 360.0])
    Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    H = np.eye(3)
    H[:2, :2], H[:2, 2] = Rm, c - Rm @ c + [tx, ty]
    return H


def live_view(ref, H_live_to_ref, seed=0):
    img = cv2.warpPerspective(ref, H_live_to_ref, (1280, 720), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REFLECT)
    noise = np.random.default_rng(seed).normal(0, 2.0, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def grid_err(Ha, Hb):
    g = np.mgrid[100:1180:60, 100:660:60].reshape(2, -1).T.astype(float).reshape(-1, 1, 2)
    return float(np.max(np.linalg.norm(cv2.perspectiveTransform(g, Ha) - cv2.perspectiveTransform(g, Hb), axis=2)))


@pytest.fixture()
def setup(tmp_path):
    ref = cv2.imread(str(REF))
    lab = tmp_path / "lab"
    cal = lab / "configs/calibration"
    cal.mkdir(parents=True)
    shutil.copy(REF, cal / REF.name)
    shutil.copy(CAM3D, cal / CAM3D.name)
    ik = tmp_path / "ik_teacher"
    ik.mkdir()
    cv2.imwrite(str(ik / "ref_top.jpg"), ref, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (ik / "ik_teacher_calib.json").write_text(json.dumps({"H_px_to_xy": H_MAP.tolist(), "other": 1}))
    twin = tmp_path / "twin/web/brickd/top_camera_3d.json"
    twin.parent.mkdir(parents=True)
    twin.write_text(CAM3D.read_text())
    return ref, R.Paths(lab=lab, ik=ik, twin_cam=twin)


class FakeMap:                                   # ik_teacher_lib.TopMap's interface
    def __init__(self, H):
        self.c, self.H0 = {"H_px_to_xy": H.tolist()}, np.asarray(H, float)
        self.set_shift(np.eye(3))

    def set_shift(self, S):
        self.shift = np.asarray(S, float)
        self.H = self.H0 @ self.shift


class FakeView:                                  # ik_teacher_lib.FittedTopView's fields the re-base touches
    def __init__(self, ref, H):
        self.map, self.ref, self.T = FakeMap(H), ref, np.array([[-0.001, 0, 0.48], [0, 0.001, -0.26], [0, 0, 1.0]])
        self.H_td = np.linalg.inv(self.T) @ self.map.H


def test_measure_recovers_known_knock_and_writes(setup):
    ref, paths = setup
    Ht = knock()
    frames = [(live_view(ref, Ht, s), None) for s in range(4)]
    m = R.measure(frames, paths, view_shift, view_shift, check_depth=False)
    assert m["frames_used"] == 4
    assert grid_err(m["H_new_to_script_ref"], Ht) < 1.5, "script homography"
    assert grid_err(m["H_new_to_chain_ref"], Ht) < 1.5, "chain homography"
    assert 10 < m["shift_px"] < 40
    assert m["frames_agree_mm"] < 1.0
    assert m["map_off_mm"] > 5                   # the old map was centimetres off on this view
    assert m["picture"].shape == (360, 1280, 3)

    w = R.write(m, "2026-12-06_120000", paths, by="test")
    cal = json.loads(paths.calib.read_text())
    assert np.allclose(cal["H_px_to_xy"], H_MAP @ m["H_new_to_script_ref"]) and cal["other"] == 1
    assert cal["recalibrations"][-1]["by"] == "test"
    bk = Path(w["backup"])
    assert np.allclose(json.loads((bk / "ik_teacher_calib.json").read_text())["H_px_to_xy"], H_MAP)
    img, H_base, rb = R.current_chain_ref(paths)
    assert rb.name == "top_rebase_2026-12-06_120000.json" and img.shape == ref.shape
    assert grid_err(H_base, Ht) < 1.5            # first re-base: H_new_to_base = H(new -> calibrated reference)
    tw = w["twin"]
    assert Path(tw["backup"]).exists() and 0.5 < tw["turn_deg"] < 5
    assert json.loads(paths.twin_cam.read_text())["rebased"]["turn_deg"] == tw["turn_deg"]


def test_apply_live_hot_reloads_script_map_and_tracker(setup):
    ref, paths = setup
    Ht = knock(1.5, -20, 9)
    live = live_view(ref, Ht, 3)
    m = R.measure([(live, None), (live_view(ref, Ht, 4), None)], paths, view_shift, view_shift, check_depth=False)
    view = FakeView(ref, H_MAP)
    geom = TopGeometry(object(), np.eye(3), "test", ref_bgr=ref.copy())
    done = R.apply_live(m, view, geom, cv2.cvtColor(live, cv2.COLOR_BGR2RGB))
    assert done["script_map"] and done["tracker"]
    assert np.allclose(view.map.H0, H_MAP @ m["H_new_to_script_ref"]) and np.allclose(view.map.shift, np.eye(3))
    assert view.ref.shape == ref.shape and np.allclose(view.H_td, np.linalg.inv(view.T) @ view.map.H)
    # the tracker re-aligned on the live frame: ~0 px against its new reference, drift = H(live -> calibrated ref)
    assert geom.drift_px < 1.0 and grid_err(geom.drift, Ht) < 1.5 and geom.drift_error == ""


def test_measure_refuses_a_camera_off_the_table(setup):
    ref, paths = setup
    rng = np.random.default_rng(1)
    junk = [(np.full((720, 1280, 3), 90, np.uint8) + rng.integers(0, 3, (720, 1280, 3), dtype=np.uint8), None)
            for _ in range(4)]
    with pytest.raises(R.RecalError) as e:
        R.measure(junk, paths, view_shift, view_shift, check_depth=False)
    assert "too far off" in str(e.value) and e.value.picture is not None


class FakePipe:
    def __init__(self, frames_rgb):
        self.frames, self.i = frames_rgb, 0

    def newest(self):                            # a new array object per frame, as the 30 fps reader gives
        self.i += 1
        return self.frames[self.i % len(self.frames)].copy()


def bare_chain(phase, rig):
    from src.chain.server import Chain
    ch = Chain.__new__(Chain)
    ch.lock, ch._eid, ch.events, ch.logfile, ch.frames, ch.tts = threading.Lock(), 0, deque(maxlen=50), io.StringIO(), {}, None
    ch.state = {"rev": 0, "phase": phase, "chat": []}
    ch.rig = rig
    return ch


def test_endpoint_refuses_while_the_arm_moves():
    rig = types.SimpleNamespace(task={"brick": "B1"})
    for phase in ("running", "planning", "loading"):
        code, body = bare_chain(phase, rig).recalibrate({})
        assert code == 409 and "busy" in body["error"], (phase, body)
    ch = bare_chain("running", rig)
    ch._autosort_waiting = True                  # auto-sort waiting, but the worker still has a task: refuse
    assert ch.recalibrate({})[0] == 409
    # over HTTP, as the page / console call it
    from http.server import ThreadingHTTPServer
    from src.chain.server import Handler
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.chain = bare_chain("running", rig)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/api/recalibrate", data=b"{}",
                                     headers={"Content-Type": "application/json"}, method="POST")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=10)
        assert e.value.code == 409 and "busy" in json.loads(e.value.read())["error"]
    finally:
        srv.shutdown()


def test_endpoint_without_camera_says_so():
    ch = bare_chain("idle", types.SimpleNamespace(task=None, cams=None))
    code, body = ch.recalibrate({})
    assert code == 422 and "camera" in body["error"]
    assert ch.state["chat"][-1]["text"].startswith("Camera not recalibrated")


def test_endpoint_end_to_end_on_live_frames(setup, monkeypatch):
    ref, paths = setup
    Ht = knock(2.5, 25, -6)
    frames = [cv2.cvtColor(live_view(ref, Ht, s), cv2.COLOR_BGR2RGB) for s in range(3)]
    geom = TopGeometry(object(), np.eye(3), "test", ref_bgr=cv2.imread(str(paths.ref_top)))
    rig = types.SimpleNamespace(task=None, cams=types.SimpleNamespace(pipe=FakePipe(frames)), _depth=None, _hi_t=0.0,
                                view=FakeView(cv2.imread(str(paths.ref_top)), H_MAP), _fits=types.SimpleNamespace(geom=geom))
    monkeypatch.setattr(R, "shift_fns", lambda: (view_shift, view_shift))
    ch = bare_chain("running", rig)
    ch._autosort_waiting = True                  # auto-sort waits for bricks, no task: allowed
    ch.recal_paths = paths
    code, body = ch.recalibrate({"frames": 3})
    assert code == 200 and body["changed"], body
    assert body["frame"] == "recal" and "recal" in ch.frames and ch.state["recal"]["n"] == 1
    assert body["live"]["script_map"] and body["live"]["tracker"] and body["after_px"] < 1.0
    assert ch.state["chat"][-1]["text"].startswith("Camera recalibrated: it was")
    json.dumps(body)                             # the response is JSON-able
    # the arm's map now maps the knocked view like the old map mapped the old view
    g = np.array([[[400.0, 300.0]]])
    xy_new = cv2.perspectiveTransform(g, rig.view.map.H0)
    xy_true = cv2.perspectiveTransform(cv2.perspectiveTransform(g, Ht), H_MAP)
    assert 1000 * np.linalg.norm(xy_new - xy_true) < 1.5          # mm
    # a second press right away: the camera is where the new reference is -> nothing to do
    rig.cams.pipe = FakePipe([cv2.cvtColor(rig.view.ref, cv2.COLOR_BGR2RGB)] * 3)
    code, body = ch.recalibrate({"frames": 3})
    assert code == 200 and not body["changed"] and body["shift_px"] < 1.0
