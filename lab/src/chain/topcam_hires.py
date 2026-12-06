"""The overhead D415 at full resolution plus depth, without touching the sort script (owner 2026-12-06: "use depth on
the overhead camera to improve tracking", "for the deproject run the cameras on higher res").

The sort script opens the camera itself (`Cameras.__init__`: rs.pipeline(), colour 1280x720 rgb8) and steers the arm
from a map fitted on 1280x720 pixels. `patched_pipeline(sink)` swaps `pyrealsense2.pipeline` while the script builds
its Cameras: the stream then runs colour 1920x1080 + depth 1280x720 (z16), the script still gets 1280x720 colour
(INTER_AREA from the full frame: same field of view, so its map holds), and about twice a second `sink(rgb_1920,
depth_m)` gets the full-resolution frame and the depth aligned to it (metres along the colour camera's axis).
If the device refuses the full-resolution mode, the stream falls back to exactly what the script asked for.

Heights: `HeightMap(cam)` turns aligned depth into height above the table with the chain's 3D top camera (factory
intrinsics, pose fitted to the depth-measured table: z = 0 is the table)."""
from __future__ import annotations

import contextlib
import logging
import time

import cv2
import numpy as np

log = logging.getLogger("chain.topcam")

FULL = (1920, 1080)          # colour, same 16:9 field of view as the script's 1280x720
SCRIPT = (1280, 720)
DEPTH = (1280, 720)
SINK_EVERY_S = 0.4
SCALE = FULL[0] / SCRIPT[0]  # full-res pixel = SCALE * script pixel


class _Colour:
    def __init__(self, a):
        self.a = a

    def get_data(self):
        return self.a


class _Frames:
    """What the script's wait_for_frames() gets: a frameset whose colour frame is the 1280x720 picture."""

    def __init__(self, pipe, fs):
        self._fs = fs
        full = np.asanyarray(fs.get_color_frame().get_data())
        self._small = cv2.resize(full, SCRIPT, interpolation=cv2.INTER_AREA)
        now = time.monotonic()
        if now - pipe.t_sink > SINK_EVERY_S:
            pipe.t_sink = now
            depth = None
            try:
                d = pipe.align.process(fs).get_depth_frame()
                if d:
                    depth = np.asanyarray(d.get_data()).astype(np.float32) * pipe.depth_scale
            except Exception:
                log.exception("depth align")
            try:
                pipe.sink(full.copy(), depth)
            except Exception:
                log.exception("hires sink")

    def get_color_frame(self):
        return _Colour(self._small)

    def __getattr__(self, k):
        return getattr(self._fs, k)


MODES = ((FULL, True), (SCRIPT, True))      # (colour size, depth on), tried in order; then the script's own mode


def _pipe_class(rs, real, sink):
    class Pipe:
        def __init__(self, *a, **k):
            self._p = real(*a, **k)
            self.sink, self.align, self.depth_scale, self.full, self.t_sink = sink, None, 0.001, False, 0.0
            self.mode, self.cfg = 0, None

        def _configure(self, cfg):
            cfg.disable_all_streams()
            if self.mode < len(MODES):
                (w, h), depth = MODES[self.mode]
                cfg.enable_stream(rs.stream.color, w, h, rs.format.rgb8, 30)
                if depth:
                    cfg.enable_stream(rs.stream.depth, DEPTH[0], DEPTH[1], rs.format.z16, 30)
            else:
                cfg.enable_stream(rs.stream.color, SCRIPT[0], SCRIPT[1], rs.format.rgb8, 30)

        def start(self, cfg, *a, **k):
            self.cfg = cfg
            while True:
                self._configure(cfg)
                try:
                    prof = self._p.start(cfg, *a, **k)
                except Exception as exc:
                    if self.mode >= len(MODES):
                        raise
                    log.warning("overhead camera mode %s refused (%s)", MODES[self.mode], exc)
                    self.mode += 1
                    continue
                self.full = self.mode < len(MODES)
                if self.full:
                    with contextlib.suppress(Exception):
                        self.depth_scale = float(prof.get_device().first_depth_sensor().get_depth_scale())
                    self.align = rs.align(rs.stream.color)
                    log.info("overhead camera: colour %dx%d + depth %dx%d (script gets %dx%d)",
                             *MODES[self.mode][0], *DEPTH, *SCRIPT)
                else:
                    log.info("overhead camera: the script's own mode (colour 1280x720, no depth)")
                return prof

        def _next_mode(self, why):
            log.warning("overhead camera mode %s: %s; next mode", MODES[self.mode], why)
            with contextlib.suppress(Exception):
                self._p.stop()
            self.mode += 1
            self.start(self.cfg)

        def wait_for_frames(self, *a, **k):
            while True:
                fs = self._p.wait_for_frames(*a, **k)
                if not self.full:
                    return fs
                for _ in range(20):                            # with depth on, a frameset can lack the colour frame
                    if fs.get_color_frame():
                        return _Frames(self, fs)
                    fs = self._p.wait_for_frames(*a, **k)
                self._next_mode("no colour frame in 20 framesets")   # 05:12: 1920x1080 + depth gave none

        def __getattr__(self, k):
            return getattr(self._p, k)
    return Pipe


@contextlib.contextmanager
def patched_pipeline(sink):
    """While active, pyrealsense2.pipeline() gives the full-resolution + depth pipe (see the module doc)."""
    try:
        import pyrealsense2 as rs
    except ImportError:
        yield
        return
    real = rs.pipeline
    rs.pipeline = _pipe_class(rs, real, sink)
    try:
        yield
    finally:
        rs.pipeline = real


class HeightMap:
    """Aligned depth (full resolution) -> height above the table, through the chain's 3D top camera (`cam`: K for
    1280x720, R, t world->camera; z = 0 is the table). Pixels are given in 1280x720 coordinates (the script's and the
    tracker's); `drift` (3x3, live -> reference) is applied first, as DriftCamera does."""

    def __init__(self, cam):
        self.K, self.R, self.t = np.asarray(cam.K, float), np.asarray(cam.R, float), np.asarray(cam.t, float)
        self.C = -self.R.T @ self.t
        self.Kinv = np.linalg.inv(self.K)

    def heights(self, depth: np.ndarray, uv: np.ndarray, drift=None) -> np.ndarray:
        """(N, 2) pixels (1280x720 live) -> (N,) heights in m (nan where depth has no value)."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        h, w = depth.shape[:2]
        sx, sy = w / SCRIPT[0], h / SCRIPT[1]
        iu = np.clip(np.round(uv[:, 0] * sx).astype(int), 0, w - 1)
        iv = np.clip(np.round(uv[:, 1] * sy).astype(int), 0, h - 1)
        d = depth[iv, iu].astype(float)
        ref = uv
        if drift is not None and not np.allclose(drift, np.eye(3)):
            p = np.c_[uv, np.ones(len(uv))] @ np.asarray(drift, float).T
            ref = p[:, :2] / p[:, 2:3]
        rays = (self.R.T @ (self.Kinv @ np.c_[ref, np.ones(len(ref))].T)).T      # world direction per unit camera z
        z = self.C[2] + d * rays[:, 2]
        z[d <= 0] = np.nan
        return z

    def top_height(self, depth: np.ndarray, mask: np.ndarray, drift=None, q: float = 80.0) -> float | None:
        """Height of an object's top from its mask (1280x720): a high percentile of its pixels' heights."""
        ys, xs = np.nonzero(mask)
        if len(xs) < 20:
            return None
        step = max(1, len(xs) // 400)
        z = self.heights(depth, np.c_[xs[::step], ys[::step]], drift)
        z = z[np.isfinite(z)]
        if len(z) < 10:
            return None
        return float(np.percentile(z, q))

    def overlay(self, rgb: np.ndarray, depth: np.ndarray, drift=None, max_h: float = 0.05) -> np.ndarray:
        """The 1280x720 picture tinted by height (0 = table .. max_h), for the page."""
        H, W = SCRIPT[1] // 4, SCRIPT[0] // 4
        vv, uu = np.mgrid[0:H, 0:W]
        uv = np.c_[uu.ravel() * 4 + 2, vv.ravel() * 4 + 2]
        z = self.heights(depth, uv, drift).reshape(H, W)
        valid = np.isfinite(z) & (z > 0.004)
        col = cv2.applyColorMap(np.clip(np.nan_to_num(z) / max_h * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        col = cv2.cvtColor(col, cv2.COLOR_BGR2RGB)
        col = cv2.resize(col, SCRIPT, interpolation=cv2.INTER_NEAREST)
        m = cv2.resize(valid.astype(np.uint8), SCRIPT, interpolation=cv2.INTER_NEAREST).astype(bool)
        base = cv2.resize(rgb, SCRIPT, interpolation=cv2.INTER_AREA) if rgb.shape[1] != SCRIPT[0] else rgb.copy()
        out = base.copy()
        out[m] = (0.45 * base[m] + 0.55 * col[m]).astype(np.uint8)
        cv2.putText(out, f"height above table 0..{1000 * max_h:.0f} mm (depth)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)
        return out
