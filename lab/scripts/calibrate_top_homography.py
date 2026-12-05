#!/usr/bin/env python3
"""Interactive 4-point FK homography calibrator for the real SO-101 Top camera.

Zero printer/ArUco scale assumptions: fits the exact 640x480 -> 480x480 straight-down
canonical homography directly from the follower arm's own MuJoCo FK (using
follower_arm_2026-12-05.json).

Torque is explicitly DISABLED on all 6 follower servos on startup and exit so you
can safely move the arm by hand.

Usage (on the Intel laptop, when Studio is not actively holding the port/camera):
  ~/so101-vla-env/bin/python ~/so101-lab/scripts/calibrate_top_homography.py
Then open http://127.0.0.1:18785 in your browser.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import threading
import time
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import mujoco as mj
import numpy as np

# Canonical straight-down bounds (must match src/sim/real_align.py)
TOPDOWN_X_RANGE = (0.00, 0.48)
TOPDOWN_Y_RANGE = (-0.26, 0.22)
TOPDOWN_SIZE = 480

FOLLOWER_SERIAL = "5C94084974"
LEADER_SERIAL = "5C94082140"
TOP_CAM_SERIAL = "349222060289"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


# ---------------------------------------------------------------------------
# Pure-pyserial Feetech STS3215 reader (no scservo_sdk dependency required)
# ---------------------------------------------------------------------------
class STS3215Bus:
    def __init__(self, port: str, baud: int = 1_000_000):
        import serial

        self.port = port
        self.ser = serial.Serial(port, baudrate=baud, timeout=0.05)
        self.lock = threading.Lock()

    @staticmethod
    def _packet(sid: int, inst: int, params: list[int]) -> bytes:
        length = len(params) + 2
        body = [sid, length, inst, *params]
        cksum = (~sum(body)) & 0xFF
        return bytes([0xFF, 0xFF, *body, cksum])

    def _txrx(self, sid: int, inst: int, params: list[int], expect_params: int) -> bytes | None:
        pkt = self._packet(sid, inst, params)
        with self.lock:
            self.ser.reset_input_buffer()
            self.ser.write(pkt)
            resp = self.ser.read(6 + expect_params)
        if len(resp) < 6 + expect_params or resp[0] != 0xFF or resp[1] != 0xFF or resp[2] != sid:
            return None
        return resp[5 : 5 + expect_params]

    def disable_torque_all(self) -> None:
        for sid in range(1, 7):
            # Addr 40 = Torque_Enable, value 0
            self._txrx(sid, 0x03, [40, 0], 0)

    def write_goal_positions_ticks(self, ticks: np.ndarray) -> None:
        # Write Goal_Position (addr 42, 2 bytes little-endian) per servo (clamped 0..4095)
        for sid in range(1, 7):
            val = int(np.clip(round(float(ticks[sid - 1])), 0, 4095))
            self._txrx(sid, 0x03, [42, val & 0xFF, (val >> 8) & 0xFF], 0)

    def read_positions_ticks(self) -> np.ndarray:
        ticks = np.zeros(6, dtype=np.float64)
        for sid in range(1, 7):
            val = None
            for _ in range(5):
                raw = self._txrx(sid, 0x02, [56, 2], 2)
                if raw is not None:
                    v = raw[0] | (raw[1] << 8)
                    # STS3215 sign-magnitude if bit 15 is set
                    if v & 0x8000:
                        v = -(v & 0x7FFF)
                    val = float(v)
                    break
                time.sleep(0.005)
            if val is None:
                raise RuntimeError(f"Failed to read Present_Position from servo ID {sid} on {self.port}")
            ticks[sid - 1] = val
        return ticks

    def close(self) -> None:
        try:
            self.disable_torque_all()
        finally:
            self.ser.close()


def find_follower_port(serial_hint: str = FOLLOWER_SERIAL, fallback: str = "/dev/ttyACM0") -> str:
    for link in sorted(glob.glob("/dev/serial/by-id/*")):
        if serial_hint in os.path.basename(link):
            return os.path.realpath(link)
    return fallback


# ---------------------------------------------------------------------------
# MuJoCo FK using exact follower_arm_2026-12-05.json calibration
# ---------------------------------------------------------------------------
class FollowerFK:
    def __init__(self, xml_path: Path, calib_path: Path):
        self.model = mj.MjModel.from_xml_path(str(xml_path))
        self.data = mj.MjData(self.model)
        self.qidx = np.array([self.model.jnt_qposadr[self.model.joint(j).id] for j in JOINTS])
        self.site_id = self.model.site("gripperframe").id
        self.cal = json.loads(calib_path.read_text())

    def ticks_to_rad(self, ticks: np.ndarray) -> np.ndarray:
        # In Studio's SO101 calibrated EEPROM, Present_Position already has Homing_Offset applied
        # so 2047 ticks == 0 deg in so101_new_calib (verified: grasp FK z = 15 mm on 68-ep dataset).
        deg = (np.asarray(ticks, dtype=np.float64) - 2047.0) * 360.0 / 4096.0
        return np.deg2rad(deg)

    def tcp_xyz(self, ticks: np.ndarray) -> np.ndarray:
        q = self.ticks_to_rad(ticks)
        self.data.qpos[self.qidx] = q
        mj.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site_id].copy()


# ---------------------------------------------------------------------------
# Camera grabber (RealSense D415 by serial, or OpenCV VideoCapture fallback)
# ---------------------------------------------------------------------------
class TopCamera:
    def __init__(self, serial_num: str = TOP_CAM_SERIAL, video_dev: int | None = None):
        self.lock = threading.Lock()
        self.frame_bgr: np.ndarray | None = None
        self.running = True
        self.backend = "none"
        self.pipe = None
        self.cap = None

        if video_dev is None:
            try:
                import pyrealsense2 as rs

                pipe = rs.pipeline()
                cfg = rs.config()
                if serial_num:
                    cfg.enable_device(serial_num)
                cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
                pipe.start(cfg)
                self.pipe = pipe
                self.backend = f"realsense:{serial_num}"
            except Exception as exc:
                print(f"[cam] pyrealsense2 failed ({exc}); falling back to OpenCV video device 0")
                video_dev = 0

        if self.pipe is None:
            cap = cv2.VideoCapture(video_dev if video_dev is not None else 0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open camera (video_dev={video_dev})")
            self.cap = cap
            self.backend = f"opencv:{video_dev}"

        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while self.running:
            if self.pipe is not None:
                try:
                    frames = self.pipe.wait_for_frames(timeout_ms=2000)
                    color = frames.get_color_frame()
                    if color:
                        img = np.asanyarray(color.get_data()).copy()
                        with self.lock:
                            self.frame_bgr = img
                except Exception:
                    time.sleep(0.05)
            elif self.cap is not None:
                ok, img = self.cap.read()
                if ok:
                    with self.lock:
                        self.frame_bgr = img
                else:
                    time.sleep(0.05)

    def get_bgr(self) -> np.ndarray | None:
        with self.lock:
            return None if self.frame_bgr is None else self.frame_bgr.copy()

    def close(self) -> None:
        self.running = False
        if self.pipe is not None:
            self.pipe.stop()
        if self.cap is not None:
            self.cap.release()


# ---------------------------------------------------------------------------
# Homography math (matches src/sim/real_align.py canonical 480x480 frame)
# ---------------------------------------------------------------------------
def world_to_topdown_pixel(xy) -> tuple[float, float]:
    x0, x1 = TOPDOWN_X_RANGE
    y0, y1 = TOPDOWN_Y_RANGE
    u = (x1 - float(xy[0])) / (x1 - x0) * (TOPDOWN_SIZE - 1)
    v = (float(xy[1]) - y0) / (y1 - y0) * (TOPDOWN_SIZE - 1)
    return u, v


def fit_homography(samples: list[dict]) -> dict:
    if len(samples) < 4:
        raise ValueError("Need at least 4 calibration points")
    src_uv = np.array([[s["u"], s["v"]] for s in samples], dtype=np.float64)
    dst_uv = np.array([world_to_topdown_pixel(s["xyz_m"][:2]) for s in samples], dtype=np.float64)
    H, _ = cv2.findHomography(src_uv, dst_uv, method=0 if len(samples) == 4 else cv2.RANSAC, ransacReprojThreshold=15.0)
    if H is None:
        raise RuntimeError("cv2.findHomography failed — ensure points are not collinear")
    # Compute per-point reprojection error in mm (1.0 px == 1.0 mm since 480 px == 480 mm!)
    proj = cv2.perspectiveTransform(src_uv.reshape(-1, 1, 2), H).reshape(-1, 2)
    mm_per_px = (TOPDOWN_X_RANGE[1] - TOPDOWN_X_RANGE[0]) * 1000.0 / (TOPDOWN_SIZE - 1)
    errs_mm = np.linalg.norm(proj - dst_uv, axis=1) * mm_per_px
    return {
        "H_raw_to_topdown": H.tolist(),
        "topdown_x_range": list(TOPDOWN_X_RANGE),
        "topdown_y_range": list(TOPDOWN_Y_RANGE),
        "topdown_size": TOPDOWN_SIZE,
        "mm_per_px": round(mm_per_px, 4),
        "rms_err_mm": round(float(np.sqrt(np.mean(errs_mm**2))), 2),
        "max_err_mm": round(float(np.max(errs_mm)), 2),
        "per_point_err_mm": [round(float(e), 2) for e in errs_mm],
    }


def map_leader_to_follower_ticks(leader_ticks: np.ndarray, leader_cal: dict, follower_cal: dict) -> np.ndarray:
    """Map Leader raw ticks -> normalized RANGE_M100_100 -> Follower raw ticks (matches Studio)."""
    out = np.zeros(6, dtype=np.float64)
    for i, j in enumerate(JOINTS):
        lmin, lmax = float(leader_cal[j]["range_min"]), float(leader_cal[j]["range_max"])
        fmin, fmax = float(follower_cal[j]["range_min"]), float(follower_cal[j]["range_max"])
        frac = np.clip((float(leader_ticks[i]) - lmin) / max(lmax - lmin, 1.0), 0.0, 1.0)
        out[i] = fmin + frac * (fmax - fmin)
    return out


class TeleopBridge:
    """Optional smooth 40Hz Leader -> Follower teleop loop inside the calibrator (stop Studio teleop first)."""

    def __init__(self, follower_bus: STS3215Bus, follower_cal: dict, leader_cal_path: Path, leader_port: str | None):
        self.follower = follower_bus
        self.fcal = follower_cal
        self.lcal = json.loads(leader_cal_path.read_text()) if leader_cal_path.is_file() else None
        self.leader_port = leader_port
        self.leader: STS3215Bus | None = None
        self.enabled = False
        self.lock = threading.Lock()
        self.running = True
        self.last_err: str | None = None
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def set_enabled(self, on: bool) -> dict:
        with self.lock:
            if not on:
                self.enabled = False
                try:
                    self.follower.disable_torque_all()
                except Exception:
                    pass
                if self.leader is not None:
                    try:
                        self.leader.close()
                    except Exception:
                        pass
                    self.leader = None
                return {"teleop": False}
            if self.lcal is None:
                return {"teleop": False, "error": "Leader calibration file not found"}
            port = self.leader_port or find_follower_port(LEADER_SERIAL, "/dev/ttyACM1")
            try:
                if self.leader is None:
                    self.leader = STS3215Bus(port)
                    self.leader.disable_torque_all()
                self.last_err = None
                self.enabled = True
                return {"teleop": True, "leader_port": port}
            except Exception as exc:
                self.enabled = False
                return {"teleop": False, "error": f"Could not open leader on {port}: {exc}"}

    def _loop(self) -> None:
        max_step_ticks = 45.0  # ~4 deg per 25ms tick -> smooth catch-up, zero jerks
        cur_cmd: np.ndarray | None = None
        while self.running:
            with self.lock:
                active = self.enabled
                leader = self.leader
            if not active or leader is None:
                cur_cmd = None
                time.sleep(0.05)
                continue
            try:
                if cur_cmd is None:
                    cur_cmd = self.follower.read_positions_ticks()
                lticks = leader.read_positions_ticks()
                target = map_leader_to_follower_ticks(lticks, self.lcal, self.fcal)
                delta = np.clip(target - cur_cmd, -max_step_ticks, max_step_ticks)
                cur_cmd = cur_cmd + delta
                self.follower.write_goal_positions_ticks(cur_cmd)
            except Exception as exc:
                self.last_err = str(exc)
            time.sleep(0.025)

    def close(self) -> None:
        self.running = False
        self.set_enabled(False)


HTML_PAGE = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>SO-101 4-Point FK Top Homography Calibrator</title>
<style>
  body { font-family: system-ui, sans-serif; background: #14161a; color: #e8ecf2; margin: 16px; }
  h2 { margin: 0 0 8px 0; }
  .bar { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-bottom: 12px; }
  button { padding: 8px 14px; border-radius: 6px; border: 1px solid #3c4452; background: #222731; color: #fff; cursor: pointer; font-weight: 600; }
  button.primary { background: #1d6bf3; border-color: #1d6bf3; }
  button.danger { background: #9b2226; border-color: #9b2226; }
  .grid { display: flex; gap: 16px; flex-wrap: wrap; align-items: flex-start; }
  .panel { background: #1c2028; padding: 12px; border-radius: 8px; border: 1px solid #2b313d; }
  img { display: block; border-radius: 4px; background: #000; }
  #rawImg { cursor: crosshair; width: 640px; height: 480px; }
  #warpImg { width: 480px; height: 480px; }
  .mono { font-family: ui-monospace, monospace; font-size: 13px; }
  table { border-collapse: collapse; margin-top: 8px; width: 100%; font-size: 13px; }
  th, td { border-bottom: 1px solid #2b313d; padding: 4px 8px; text-align: right; }
  th:first-child, td:first-child { text-align: left; }
</style>
</head>
<body>
<h2>SO-101 4-Point FK Top Homography Calibrator (Torque OFF)</h2>
<div class="bar">
  <span>1. Move follower gripper tip by hand to touch table at 4–6 spread-out points.</span>
  <span>2. Click directly on the gripper tip in the left image.</span>
  <span>3. Click <b>Fit &amp; Save</b>, then move arm around to verify green dot tracks tip!</span>
</div>
<div class="bar">
  <button class="primary" onclick="fitAndSave()">Fit &amp; Save Homography</button>
  <button id="teleopBtn" onclick="toggleTeleop()">Teleop: OFF (Hand Mode)</button>
  <button onclick="undoPoint()">Undo Last Point</button>
  <button class="danger" onclick="clearPoints()">Clear All</button>
  <span id="liveFk" class="mono">FK: ...</span>
  <span id="status" class="mono" style="color:#6ee7b7"></span>
</div>
<div class="grid">
  <div class="panel">
    <div style="margin-bottom:6px"><b>Raw Top Camera (640×480) — Click gripper tip</b></div>
    <img id="rawImg" src="/raw.jpg">
  </div>
  <div class="panel">
    <div style="margin-bottom:6px"><b>Warped Straight-Down Preview (480×480, green dot = live FK)</b></div>
    <img id="warpImg" src="/warp.jpg">
  </div>
</div>
<div class="panel" style="margin-top:14px; max-width:1150px">
  <b>Recorded Calibration Points</b>
  <table class="mono" id="ptsTable">
    <thead><tr><th>#</th><th>u, v (px)</th><th>FK x, y, z (mm)</th><th>Reproj err (mm)</th></tr></thead>
    <tbody></tbody>
  </table>
</div>
<script>
const rawImg = document.getElementById('rawImg');
const warpImg = document.getElementById('warpImg');

rawImg.addEventListener('click', async (ev) => {
  const r = rawImg.getBoundingClientRect();
  const u = Math.round((ev.clientX - r.left) * 640 / r.width);
  const v = Math.round((ev.clientY - r.top) * 480 / r.height);
  const res = await fetch('/api/add_point', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({u, v})
  }).then(r => r.json());
  if (res.error) document.getElementById('status').textContent = 'ERR: ' + res.error;
  else document.getElementById('status').textContent = `Added #${res.count} at (${u},${v})`;
  refreshState();
});

let teleopOn = false;
async function toggleTeleop() {
  const res = await fetch('/api/teleop', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({enabled: !teleopOn})
  }).then(r => r.json());
  if (res.error) {
    document.getElementById('status').textContent = 'TELEOP ERR: ' + res.error;
  } else {
    teleopOn = !!res.teleop;
    updateTeleopBtn();
    document.getElementById('status').textContent = teleopOn ? 'Teleop ON (move Leader arm)' : 'Teleop OFF (Follower torque disabled)';
  }
}
function updateTeleopBtn() {
  const b = document.getElementById('teleopBtn');
  b.textContent = teleopOn ? 'Teleop: ON (Click to Stop)' : 'Teleop: OFF (Hand Mode)';
  b.style.background = teleopOn ? '#15803d' : '#222731';
  b.style.borderColor = teleopOn ? '#22c55e' : '#3c4452';
}
async function undoPoint() { await fetch('/api/undo', {method:'POST'}); refreshState(); }
async function clearPoints() { await fetch('/api/clear', {method:'POST'}); refreshState(); }
async function fitAndSave() {
  const res = await fetch('/api/fit_save', {method:'POST'}).then(r => r.json());
  if (res.error) {
    document.getElementById('status').textContent = 'ERR: ' + res.error;
  } else {
    document.getElementById('status').textContent =
      `SAVED ${res.saved_path} | RMS=${res.fit.rms_err_mm}mm max=${res.fit.max_err_mm}mm`;
  }
  refreshState();
}

async function refreshState() {
  try {
    const s = await fetch('/api/state').then(r => r.json());
    if (typeof s.teleop === 'boolean') { teleopOn = s.teleop; updateTeleopBtn(); }
    if (s.live_xyz_mm) {
      document.getElementById('liveFk').textContent =
        `Live FK: x=${s.live_xyz_mm[0]}mm y=${s.live_xyz_mm[1]}mm z=${s.live_xyz_mm[2]}mm`;
    }
    const tb = document.querySelector('#ptsTable tbody');
    tb.innerHTML = '';
    const errs = (s.fit && s.fit.per_point_err_mm) || [];
    (s.samples || []).forEach((p, i) => {
      const xyz = p.xyz_m.map(v => (v * 1000).toFixed(1));
      const tr = document.createElement('tr');
      tr.innerHTML = `<td>${i+1}</td><td>${p.u}, ${p.v}</td><td>${xyz.join(', ')}</td><td>${errs[i] ?? '—'}</td>`;
      tb.appendChild(tr);
    });
  } catch (e) {}
}

setInterval(() => {
  const t = Date.now();
  rawImg.src = '/raw.jpg?t=' + t;
  warpImg.src = '/warp.jpg?t=' + t;
  refreshState();
}, 250);
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default="", help="Follower serial port (auto-detected by USB serial 5C94084974 if omitted)")
    ap.add_argument("--leader-port", default="", help="Leader serial port (auto-detected by USB serial 5C94082140 if omitted)")
    ap.add_argument("--xml", type=Path, default=Path.home() / "so101-lab/assets/so101/menagerie/so101.xml")
    ap.add_argument("--calib", type=Path, default=Path.home() / "so101-lab/calibration/follower_arm_2026-12-05.json")
    ap.add_argument("--leader-calib", type=Path, default=Path.home() / "so101-lab/calibration/leader_arm_2026-12-05.json")
    ap.add_argument("--out", type=Path, default=Path.home() / "so101-lab/calibration/top_homography_2026-12-05.json")
    ap.add_argument("--top-serial", default=TOP_CAM_SERIAL)
    ap.add_argument("--video-dev", type=int, default=None, help="Optional OpenCV /dev/videoN index if skipping pyrealsense2")
    ap.add_argument("--http-port", type=int, default=18785)
    args = ap.parse_args()

    # Fallback local paths if run inside the dev repo
    if not args.xml.is_file():
        repo_xml = Path(__file__).resolve().parents[1] / "assets/so101/menagerie/so101.xml"
        if repo_xml.is_file():
            args.xml = repo_xml
    if not args.calib.is_file():
        repo_cal = Path(__file__).resolve().parents[1] / "configs/calibration/follower_arm_2026-12-05.json"
        if repo_cal.is_file():
            args.calib = repo_cal
    if not args.leader_calib.is_file():
        repo_lcal = Path(__file__).resolve().parents[1] / "configs/calibration/leader_arm_2026-12-05.json"
        if repo_lcal.is_file():
            args.leader_calib = repo_lcal

    dev = args.port or find_follower_port()
    print(f"[cal] Connecting to follower on {dev} (torque OFF)...", flush=True)
    bus = STS3215Bus(dev)
    bus.disable_torque_all()
    fk = FollowerFK(args.xml, args.calib)
    teleop = TeleopBridge(bus, fk.cal, args.leader_calib, args.leader_port or None)
    cam = TopCamera(serial_num=args.top_serial, video_dev=args.video_dev)
    print(f"[cal] Camera ready ({cam.backend}). Open http://127.0.0.1:{args.http_port}", flush=True)

    state = {"samples": [], "fit": None, "H": None}
    state_lock = threading.Lock()

    def live_xyz():
        try:
            ticks = bus.read_positions_ticks()
            return fk.tcp_xyz(ticks), ticks
        except Exception:
            return None, None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send(self, body: bytes, ctype: str, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                self._send(HTML_PAGE.encode(), "text/html; charset=utf-8")
                return
            if path == "/raw.jpg":
                img = cam.get_bgr()
                if img is None:
                    img = np.zeros((480, 640, 3), dtype=np.uint8)
                with state_lock:
                    for i, s in enumerate(state["samples"], 1):
                        cv2.circle(img, (s["u"], s["v"]), 7, (0, 255, 0), 2, cv2.LINE_AA)
                        cv2.putText(img, str(i), (s["u"] + 9, s["v"] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                self._send(buf.tobytes() if ok else b"", "image/jpeg")
                return
            if path == "/warp.jpg":
                img = cam.get_bgr()
                with state_lock:
                    H = state["H"]
                if img is not None and H is not None:
                    warped = cv2.warpPerspective(img, H, (TOPDOWN_SIZE, TOPDOWN_SIZE), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
                    xyz, _ = live_xyz()
                    if xyz is not None:
                        u, v = world_to_topdown_pixel(xyz[:2])
                        u, v = int(round(u)), int(round(v))
                        if 0 <= u < TOPDOWN_SIZE and 0 <= v < TOPDOWN_SIZE:
                            cv2.drawMarker(warped, (u, v), (0, 0, 0), cv2.MARKER_CROSS, 24, 4)
                            cv2.drawMarker(warped, (u, v), (30, 255, 65), cv2.MARKER_CROSS, 24, 2)
                else:
                    warped = np.zeros((TOPDOWN_SIZE, TOPDOWN_SIZE, 3), dtype=np.uint8)
                    cv2.putText(warped, "Record >=4 pts & click Fit", (75, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (180, 180, 180), 2)
                ok, buf = cv2.imencode(".jpg", warped, [cv2.IMWRITE_JPEG_QUALITY, 85])
                self._send(buf.tobytes() if ok else b"", "image/jpeg")
                return
            if path == "/api/state":
                xyz, _ = live_xyz()
                with state_lock:
                    payload = {
                        "samples": state["samples"],
                        "fit": state["fit"],
                        "teleop": teleop.enabled,
                        "live_xyz_mm": [round(float(v) * 1000.0, 1) for v in xyz] if xyz is not None else None,
                    }
                self._send(json.dumps(payload).encode(), "application/json")
                return
            self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

        def do_POST(self):
            path = urlparse(self.path).path
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            if path == "/api/teleop":
                data = json.loads(raw.decode())
                res = teleop.set_enabled(bool(data.get("enabled", False)))
                self._send(json.dumps(res).encode(), "application/json")
                return
            if path == "/api/add_point":
                data = json.loads(raw.decode())
                xyz, ticks = live_xyz()
                if xyz is None:
                    self._send(json.dumps({"error": "Failed to read follower servos"}).encode(), "application/json")
                    return
                sample = {
                    "u": int(data["u"]),
                    "v": int(data["v"]),
                    "xyz_m": [round(float(v), 5) for v in xyz],
                    "ticks": [round(float(v), 1) for v in ticks],
                }
                with state_lock:
                    state["samples"].append(sample)
                    if len(state["samples"]) >= 4:
                        try:
                            fit = fit_homography(state["samples"])
                            state["fit"] = fit
                            state["H"] = np.array(fit["H_raw_to_topdown"], dtype=np.float64)
                        except Exception:
                            pass
                    cnt = len(state["samples"])
                self._send(json.dumps({"ok": True, "count": cnt, "sample": sample}).encode(), "application/json")
                return
            if path == "/api/undo":
                with state_lock:
                    if state["samples"]:
                        state["samples"].pop()
                    if len(state["samples"]) >= 4:
                        fit = fit_homography(state["samples"])
                        state["fit"] = fit
                        state["H"] = np.array(fit["H_raw_to_topdown"], dtype=np.float64)
                    else:
                        state["fit"] = None
                        state["H"] = None
                self._send(b'{"ok":true}', "application/json")
                return
            if path == "/api/clear":
                with state_lock:
                    state["samples"].clear()
                    state["fit"] = None
                    state["H"] = None
                self._send(b'{"ok":true}', "application/json")
                return
            if path == "/api/fit_save":
                with state_lock:
                    samples = list(state["samples"])
                try:
                    fit = fit_homography(samples)
                except Exception as exc:
                    self._send(json.dumps({"error": str(exc)}).encode(), "application/json")
                    return
                with state_lock:
                    state["fit"] = fit
                    state["H"] = np.array(fit["H_raw_to_topdown"], dtype=np.float64)
                out_payload = {
                    "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "camera_backend": cam.backend,
                    "follower_port": dev,
                    "follower_calib": str(args.calib),
                    "samples": samples,
                    **fit,
                }
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(out_payload, indent=2) + "\n")
                latest = args.out.parent / "latest_top_homography.json"
                latest.write_text(json.dumps(out_payload, indent=2) + "\n")
                print(f"[cal] SAVED {args.out} (RMS={fit['rms_err_mm']} mm, max={fit['max_err_mm']} mm)", flush=True)
                self._send(json.dumps({"ok": True, "saved_path": str(args.out), "fit": fit}).encode(), "application/json")
                return
            self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

    srv = ThreadingHTTPServer(("0.0.0.0", args.http_port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        teleop.close()
        cam.close()
        bus.close()


if __name__ == "__main__":
    main()
