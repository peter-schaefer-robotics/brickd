"""topcam_hires: the overhead pipe's reader thread (30 fps newest picture, fresh frames for the script, depth sink,
mode fallback when colour frames stop), on a fake pyrealsense2."""
from __future__ import annotations

import threading
import time
import types

import numpy as np

from src.chain import topcam_hires as T


class _F:
    def __init__(self, a):
        self.a = a

    def get_data(self):
        return self.a

    def __bool__(self):
        return self.a is not None


class _FS:
    def __init__(self, colour, depth):
        self.c, self.d = colour, depth

    def get_color_frame(self):
        return _F(self.c)

    def get_depth_frame(self):
        return _F(self.d)


def fake_rs(no_colour_in_full=False):
    rs = types.SimpleNamespace()
    rs.stream = types.SimpleNamespace(color="color", depth="depth")
    rs.format = types.SimpleNamespace(rgb8="rgb8", z16="z16")

    class Cfg:
        def __init__(self):
            self.streams = []

        def disable_all_streams(self):
            self.streams = []

        def enable_stream(self, s, w, h, f, fps):
            self.streams.append((s, w, h))

    class Pipe:
        def __init__(self):
            self.cfg, self.n, self.running = None, 0, False

        def start(self, cfg):
            self.cfg, self.running = cfg, True
            dev = types.SimpleNamespace(first_depth_sensor=lambda: types.SimpleNamespace(get_depth_scale=lambda: 0.001))
            return types.SimpleNamespace(get_device=lambda: dev)

        def stop(self):
            self.running = False

        def wait_for_frames(self, timeout=3000):
            if not self.running:
                raise RuntimeError("stopped")
            time.sleep(1 / 60)
            self.n += 1
            w, h = next((w, h) for s, w, h in self.cfg.streams if s == "color")
            full = w == 1920
            col = None if (no_colour_in_full and full) else np.full((h, w, 3), self.n % 250, np.uint8)
            return _FS(col, np.full((720, 1280), 600, np.uint16))

    class Align:
        def __init__(self, s):
            pass

        def process(self, fs):
            return fs

    rs.config, rs.pipeline, rs.align = Cfg, Pipe, Align
    return rs


def _make(rs, sink):
    P = T._pipe_class(rs, rs.pipeline, sink)
    p = P()
    cfg = rs.config()
    cfg.enable_stream("color", 1280, 720, "rgb8", 30)
    p.start(cfg)
    return p


def test_reader_gives_fresh_frames_and_newest_and_depth():
    got = []
    p = _make(fake_rs(), lambda full, depth: got.append((full.shape, None if depth is None else float(depth.mean()))))
    try:
        a = p.wait_for_frames().get_color_frame().get_data()
        b = p.wait_for_frames().get_color_frame().get_data()
        assert a.shape == (720, 1280, 3) and b.shape == (720, 1280, 3)
        assert int(b[0, 0, 0]) != int(a[0, 0, 0])                 # a new picture per call
        time.sleep(0.6)
        assert p.newest() is not None and p.newest().shape == (720, 1280, 3)
        assert got and got[0][0] == (1080, 1920, 3) and abs(got[0][1] - 0.6) < 1e-6   # full res + depth in m
    finally:
        p.stop()
    assert p.reader is None


def test_restart_after_stop_like_the_script():
    p = _make(fake_rs(), lambda *a: None)
    try:
        p.wait_for_frames()
        p.stop()
        p.start(p.cfg)                                            # the script's top_frame() restart path
        assert p.wait_for_frames().get_color_frame().get_data() is not None
    finally:
        p.stop()


def test_falls_back_when_full_mode_gives_no_colour():
    p = _make(fake_rs(no_colour_in_full=True), lambda *a: None)
    try:
        assert p.mode == 0
        f = p.wait_for_frames(timeout_ms=8000).get_color_frame().get_data()
        assert f.shape == (720, 1280, 3) and p.mode == 1          # 1280x720 + depth
    finally:
        p.stop()
    assert not any(t.name == "topcam-reader" and t.is_alive() for t in threading.enumerate())


def test_frame_signature_big_frames():
    from src.chain.server import frame_sig
    a = np.zeros((720, 1280, 3), np.uint8)
    b = a.copy()
    b[340, 690] = 255                                             # on the sparse grid (17 x 23)
    assert frame_sig(a) == frame_sig(a.copy())
    assert frame_sig(a) != frame_sig(b)
    assert frame_sig(np.zeros((360, 640, 3), np.uint8)) != frame_sig(np.zeros((720, 1280, 3), np.uint8)[:360, :640].copy().reshape(360, 640, 3)[:, :639])
