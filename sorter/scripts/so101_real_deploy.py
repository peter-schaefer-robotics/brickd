#!/usr/bin/env python3
"""Safe real-robot click-to-pick deployment runner for SO-101 (SmolVLA / Pi0.5 on Intel XPU).

Uses the exact calibrated Top straight-down homography (latest_top_homography.json),
real-time D415 depth background cutout on Side (matching sim cutout!), and 5 hard safety layers:
  1. DRY RUN default ON (runs full policy inference + logs targets with torque OFF)
  2. BIG RED E-STOP button + Ctrl-C immediately disables torque on all 6 servos
  3. Per-step slew-rate clamp (default 3.0 deg / step -> slow, smooth motion, zero jerks)
  4. Pre-send MuJoCo FK floor guard (z >= 5 mm) + calibrated [range_min, range_max] clamp
  5. Reduced servo Torque_Limit (default 50% = 500/1000) so any bump stalls softly

Usage (on the Intel laptop, with Studio teleop stopped):
  ~/so101-vla-env/bin/python ~/so101-lab/scripts/so101_real_deploy.py \
      --checkpoint ~/so101-models/smolvla_deploy_010000/pretrained_model --device xpu
Then open http://<robot-laptop-ip>:18786/ in your browser.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import mujoco as mj
import numpy as np
import torch

PROMPT_COMBINED = "pick up the brick at the green crosshair and place it in the blue-circled bin"
FOLLOWER_SERIAL = "5C94084974"
LEADER_SERIAL = "5C94082140"
TOP_CAM_SERIAL = "349222060289"
SIDE_CAM_SERIAL = "243722064945"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


# ---------------------------------------------------------------------------
# Pure-pyserial STS3215 driver with safety torque cap
# ---------------------------------------------------------------------------
class SafeSTS3215:
    def __init__(self, port: str, baud: int = 1_000_000):
        import serial

        self.port = port
        self.ser = serial.Serial(port, baudrate=baud, timeout=0.05)
        self.lock = threading.Lock()

    @staticmethod
    def _packet(sid: int, inst: int, params: list[int]) -> bytes:
        body = [sid, len(params) + 2, inst, *params]
        cksum = (~sum(body)) & 0xFF
        return bytes([0xFF, 0xFF, *body, cksum])

    def _txrx(self, sid: int, inst: int, params: list[int], expect: int) -> bytes | None:
        pkt = self._packet(sid, inst, params)
        with self.lock:
            self.ser.reset_input_buffer()
            self.ser.write(pkt)
            resp = self.ser.read(6 + expect)
        if len(resp) < 6 + expect or resp[0] != 0xFF or resp[1] != 0xFF or resp[2] != sid:
            return None
        return resp[5 : 5 + expect]

    def disable_torque_all(self) -> None:
        for sid in range(1, 7):
            self._txrx(sid, 0x03, [40, 0], 0)

    def set_torque_limit_pct(self, pct: int = 50) -> None:
        # STS3215 RAM addr 48 = Torque_Limit (0..1000)
        val = int(np.clip(round(pct * 10), 100, 1000))
        for sid in range(1, 7):
            self._txrx(sid, 0x03, [48, val & 0xFF, (val >> 8) & 0xFF], 0)

    def read_positions_ticks(self) -> np.ndarray:
        ticks = np.zeros(6, dtype=np.float64)
        for sid in range(1, 7):
            val = None
            for _ in range(5):
                raw = self._txrx(sid, 0x02, [56, 2], 2)
                if raw is not None:
                    v = raw[0] | (raw[1] << 8)
                    if v & 0x8000:
                        v = -(v & 0x7FFF)
                    val = float(v)
                    break
                time.sleep(0.004)
            if val is None:
                raise RuntimeError(f"Failed to read servo ID {sid} on {self.port}")
            ticks[sid - 1] = val
        return ticks

    def write_goal_positions_ticks(self, ticks: np.ndarray) -> None:
        for sid in range(1, 7):
            val = int(np.clip(round(float(ticks[sid - 1])), 0, 4095))
            self._txrx(sid, 0x03, [42, val & 0xFF, (val >> 8) & 0xFF], 0)

    def close(self) -> None:
        try:
            self.disable_torque_all()
        finally:
            self.ser.close()


def find_serial_port(serial_hint: str, fallback: str) -> str:
    for link in sorted(glob.glob("/dev/serial/by-id/*")):
        if serial_hint in os.path.basename(link):
            return os.path.realpath(link)
    return fallback


def find_hand_video() -> str | int:
    for link in sorted(glob.glob("/dev/v4l/by-id/*Innomaker*index0")):
        return os.path.realpath(link)
    return 16


# ---------------------------------------------------------------------------
# Calibration + FK table-floor guard
# ---------------------------------------------------------------------------
class SafetyKinematics:
    def __init__(self, xml_path: Path, calib_path: Path, floor_z_m: float = 0.005):
        self.model = mj.MjModel.from_xml_path(str(xml_path))
        self.data = mj.MjData(self.model)
        self.qidx = np.array([self.model.jnt_qposadr[self.model.joint(j).id] for j in JOINTS])
        self.site_id = self.model.site("gripperframe").id
        self.cal = json.loads(calib_path.read_text())
        self.cmin = np.array([float(self.cal[j]["range_min"]) for j in JOINTS[:5]], dtype=np.float64)
        self.cmax = np.array([float(self.cal[j]["range_max"]) for j in JOINTS[:5]], dtype=np.float64)
        self.gmin = float(self.cal["gripper"]["range_min"])
        self.gmax = float(self.cal["gripper"]["range_max"])
        self.floor_z_m = floor_z_m

    def ticks_to_m100(self, ticks: np.ndarray) -> np.ndarray:
        t = np.asarray(ticks, dtype=np.float64)
        body = (t[:5] - self.cmin) / (self.cmax - self.cmin) * 200.0 - 100.0
        grip = (t[5:6] - self.gmin) / (self.gmax - self.gmin) * 100.0
        return np.concatenate([body, grip]).astype(np.float32)

    def m100_to_ticks(self, m100: np.ndarray) -> np.ndarray:
        a = np.asarray(m100, dtype=np.float64)
        body = (a[:5] + 100.0) / 200.0 * (self.cmax - self.cmin) + self.cmin
        grip = a[5:6] / 100.0 * (self.gmax - self.gmin) + self.gmin
        ticks = np.concatenate([body, grip])
        lo = np.append(self.cmin, self.gmin)
        hi = np.append(self.cmax, self.gmax)
        return np.clip(ticks, lo, hi)

    def fk_xyz(self, ticks: np.ndarray) -> np.ndarray:
        q_rad = np.deg2rad((np.asarray(ticks, dtype=np.float64) - 2047.0) * 360.0 / 4096.0)
        self.data.qpos[self.qidx] = q_rad
        mj.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site_id].copy()

    def filter_safe_ticks(self, cur_ticks: np.ndarray, target_ticks: np.ndarray, max_step_deg: float) -> tuple[np.ndarray, bool]:
        """Clamp step size and reject/hold body joints if FK would drop below floor_z_m."""
        max_step_ticks = max_step_deg * 4096.0 / 360.0
        lo = np.append(self.cmin, self.gmin)
        hi = np.append(self.cmax, self.gmax)
        clamped = np.clip(target_ticks, lo, hi)
        stepped = cur_ticks + np.clip(clamped - cur_ticks, -max_step_ticks, max_step_ticks)
        xyz = self.fk_xyz(stepped)
        if xyz[2] < self.floor_z_m:
            # Hold body joints safely; allow gripper opening/closing
            safe = cur_ticks.copy()
            safe[5] = stepped[5]
            return safe, True
        return stepped, False


# ---------------------------------------------------------------------------
# 3-camera grabber (Top D415, Side D415 + depth cutout, Hand U20CAM)
# ---------------------------------------------------------------------------
class RigCameras:
    def __init__(self, H_top: np.ndarray, topdown_size: int = 480, side_cutout_m: float = 0.72):
        import pyrealsense2 as rs

        self.H_top = H_top
        self.topdown_size = topdown_size
        self.side_cutout_m = side_cutout_m
        self.use_side_cutout = True
        self.lock = threading.Lock()
        self.frames: dict[str, np.ndarray | None] = {"top": None, "side": None, "hand": None}
        self.running = True

        # Top D415 (color only, 15fps to leave plenty of USB bandwidth)
        self.top_pipe = rs.pipeline()
        cfg_t = rs.config()
        cfg_t.enable_device(TOP_CAM_SERIAL)
        cfg_t.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 15)
        self.top_pipe.start(cfg_t)

        # Side D415 (aligned color + depth at 15fps for clean real-time background cutout)
        self.side_pipe = rs.pipeline()
        cfg_s = rs.config()
        cfg_s.enable_device(SIDE_CAM_SERIAL)
        cfg_s.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 15)
        cfg_s.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
        self.side_prof = self.side_pipe.start(cfg_s)
        self.side_depth_scale = self.side_prof.get_device().first_depth_sensor().get_depth_scale()
        self.side_align = rs.align(rs.stream.color)
        from src.vision.depth_cutout import DepthCutoutFilter
        self.side_filter = DepthCutoutFilter(max_depth_m=side_cutout_m, use_rs_filters=True)

        # Hand Innomaker USB cam (V4L2 + MJPG to avoid USB bandwidth exhaustion alongside 2x D415)
        hand_dev = find_hand_video()
        self.hand_cap = cv2.VideoCapture(hand_dev, cv2.CAP_V4L2)
        self.hand_cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.hand_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.hand_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.hand_cap.set(cv2.CAP_PROP_FPS, 30)
        if not self.hand_cap.isOpened():
            raise RuntimeError(f"Could not open Hand camera {hand_dev}")

        self.threads = [
            threading.Thread(target=self._loop_top, daemon=True),
            threading.Thread(target=self._loop_side, daemon=True),
            threading.Thread(target=self._loop_hand, daemon=True),
        ]
        for th in self.threads:
            th.start()

    def _loop_top(self):
        while self.running:
            try:
                fs = self.top_pipe.wait_for_frames(timeout_ms=2000)
                cf = fs.get_color_frame()
                if cf:
                    rgb = np.asanyarray(cf.get_data())
                    warped = cv2.warpPerspective(
                        rgb, self.H_top, (self.topdown_size, self.topdown_size),
                        flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0),
                    )
                    with self.lock:
                        self.frames["top"] = warped
            except Exception:
                time.sleep(0.03)

    def _loop_side(self):
        while self.running:
            try:
                fs = self.side_pipe.wait_for_frames(timeout_ms=2000)
                aligned = self.side_align.process(fs)
                cf = aligned.get_color_frame()
                df = aligned.get_depth_frame()
                if cf:
                    rgb = np.asanyarray(cf.get_data()).copy()
                    if df and self.use_side_cutout:
                        df = self.side_filter.filter_rs_depth(df)
                        depth_m = np.asanyarray(df.get_data()).astype(np.float32) * self.side_depth_scale
                        rgb = self.side_filter.apply(rgb, depth_m)
                    with self.lock:
                        self.frames["side"] = rgb
            except Exception:
                time.sleep(0.03)

    def _loop_hand(self):
        while self.running:
            ok, bgr = self.hand_cap.read()
            if ok:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                with self.lock:
                    self.frames["hand"] = rgb
            else:
                time.sleep(0.03)

    def get_cam(self, name: str) -> np.ndarray | None:
        with self.lock:
            v = self.frames.get(name)
            return None if v is None else v.copy()

    def snapshot(self) -> dict[str, np.ndarray] | None:
        with self.lock:
            if any(v is None for v in self.frames.values()):
                return None
            return {k: v.copy() for k, v in self.frames.items()}

    def close(self):
        self.running = False
        for p in (self.top_pipe, self.side_pipe):
            try:
                p.stop()
            except Exception:
                pass
        self.hand_cap.release()


def map_leader_to_follower_ticks(leader_ticks: np.ndarray, leader_cal: dict, follower_cal: dict) -> np.ndarray:
    out = np.zeros(6, dtype=np.float64)
    for i, j in enumerate(JOINTS):
        lmin, lmax = float(leader_cal[j]["range_min"]), float(leader_cal[j]["range_max"])
        fmin, fmax = float(follower_cal[j]["range_min"]), float(follower_cal[j]["range_max"])
        frac = np.clip((float(leader_ticks[i]) - lmin) / max(lmax - lmin, 1.0), 0.0, 1.0)
        out[i] = fmin + frac * (fmax - fmin)
    return out


class TeleopHelper:
    """Smooth 40Hz Leader -> Follower teleop right inside the runner so you can park/reset the arm anytime."""

    def __init__(self, follower: SafeSTS3215, fcal: dict, lcal_path: Path):
        self.follower = follower
        self.fcal = fcal
        self.lcal = json.loads(lcal_path.read_text()) if lcal_path.is_file() else None
        self.leader: SafeSTS3215 | None = None
        self.enabled = False
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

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
                return {"teleop": False, "error": "Leader calibration missing"}
            port = find_serial_port(LEADER_SERIAL, "/dev/ttyACM1")
            try:
                if self.leader is None:
                    self.leader = SafeSTS3215(port)
                    self.leader.disable_torque_all()
                self.follower.set_torque_limit_pct(80)
                self.enabled = True
                return {"teleop": True}
            except Exception as exc:
                self.enabled = False
                return {"teleop": False, "error": str(exc)}

    def _loop(self):
        max_step = 55.0
        cur: np.ndarray | None = None
        while self.running:
            with self.lock:
                on, leader = self.enabled, self.leader
            if not on or leader is None:
                cur = None
                time.sleep(0.05)
                continue
            try:
                if cur is None:
                    cur = self.follower.read_positions_ticks()
                lt = leader.read_positions_ticks()
                tgt = map_leader_to_follower_ticks(lt, self.lcal, self.fcal)
                cur = cur + np.clip(tgt - cur, -max_step, max_step)
                self.follower.write_goal_positions_ticks(cur)
            except Exception:
                pass
            time.sleep(0.025)

    def close(self):
        self.running = False
        self.set_enabled(False)


def annotate_top(rgb: np.ndarray, src_uv, dst_uv, *, draw_reach: bool = False) -> np.ndarray:
    out = rgb.copy()
    h, w = out.shape[:2]
    if draw_reach:
        # Subtle UI-only reach arc (r = 360mm around robot base at world (0,0) -> pixel (479, 260))
        cv2.circle(out, (w - 1, int(round(0.26 / 0.48 * (h - 1)))), int(round(0.36 / 0.48 * (h - 1))), (120, 120, 120), 1, cv2.LINE_AA)
    if src_uv is not None:
        u, v = int(np.clip(src_uv[0], 0, w - 1)), int(np.clip(src_uv[1], 0, h - 1))
        cv2.drawMarker(out, (u, v), (0, 0, 0), cv2.MARKER_CROSS, 34, 5, cv2.LINE_8)
        cv2.drawMarker(out, (u, v), (30, 255, 65), cv2.MARKER_CROSS, 34, 2, cv2.LINE_8)
    if dst_uv is not None:
        u, v = int(np.clip(dst_uv[0], 0, w - 1)), int(np.clip(dst_uv[1], 0, h - 1))
        cv2.circle(out, (u, v), 22, (0, 0, 0), 6, cv2.LINE_8)
        cv2.circle(out, (u, v), 22, (35, 120, 255), 3, cv2.LINE_8)
    return out


class PolicyWrapper:
    def __init__(self, path: str, device: str):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        if device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            print("[policy] XPU unavailable, falling back to CPU", flush=True)
            device = "cpu"
        self.device = device
        self.use_bf16 = device in ("xpu", "cuda")
        self.cfg = PreTrainedConfig.from_pretrained(path)
        self.cfg.device = device
        self.policy = get_policy_class(self.cfg.type).from_pretrained(path, config=self.cfg).to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            self.cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}}
        )
        self.image_keys = list(self.cfg.image_features)
        # Warm up 1 dummy pass so JIT/XPU kernels are ready before the first click
        dummy_imgs = {
            key.split(".")[-1]: np.zeros((self.cfg.image_features[key].shape[1], self.cfg.image_features[key].shape[2], 3), dtype=np.uint8)
            for key in self.image_keys
        }
        self.predict(dummy_imgs, np.zeros(6, dtype=np.float32))
        print(f"[policy] Loaded & warmed {self.cfg.type} on {device} (bf16={self.use_bf16}, keys={self.image_keys})", flush=True)

    def predict(self, imgs: dict[str, np.ndarray], state_m100: np.ndarray) -> np.ndarray:
        batch = {"observation.state": torch.as_tensor(state_m100, dtype=torch.float32), "task": PROMPT_COMBINED}
        for key in self.image_keys:
            cam = key.split(".")[-1]
            im = imgs[cam]
            shape = self.cfg.image_features[key].shape
            if im.shape[:2] != (shape[1], shape[2]):
                im = cv2.resize(im, (shape[2], shape[1]), interpolation=cv2.INTER_AREA)
            batch[key] = torch.as_tensor(im).permute(2, 0, 1).float() / 255.0
        batch = self.pre(batch)
        with torch.inference_mode():
            if self.use_bf16:
                with torch.autocast(self.device, dtype=torch.bfloat16):
                    out = self.policy.predict_action_chunk(batch)
            else:
                out = self.policy.predict_action_chunk(batch)
        out = self.post(out)
        arr = out.float().cpu().numpy() if hasattr(out, "cpu") else np.asarray(out, dtype=np.float32)
        return arr.reshape(-1, arr.shape[-1])[:, :6]


HTML_PAGE = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>SO-101 Safe Real-Robot Zero-Shot Runner</title>
<style>
  body { font-family: system-ui, sans-serif; background: #12151a; color: #e8ecf2; margin: 16px; }
  .bar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 12px; }
  button { padding: 9px 14px; border-radius: 6px; border: 1px solid #3c4452; background: #222731; color: #fff; cursor: pointer; font-weight: 700; }
  button.estop { background: #dc2626; border-color: #ef4444; font-size: 16px; padding: 10px 22px; }
  button.go { background: #15803d; border-color: #22c55e; }
  button.step { background: #1d6bf3; border-color: #3b82f6; }
  .grid { display: flex; gap: 12px; flex-wrap: wrap; }
  .panel { background: #1c2028; padding: 10px; border-radius: 8px; border: 1px solid #2b313d; }
  img { display: block; border-radius: 4px; background: #000; }
  #topImg { cursor: crosshair; width: 480px; height: 480px; }
  #sideImg, #handImg { width: 420px; height: 315px; }
  .mono { font-family: ui-monospace, monospace; font-size: 13px; }
</style>
</head>
<body>
<h2 style="margin:0 0 8px 0">SO-101 Safe Zero-Shot Runner (Click Source &amp; Goal on Top)</h2>
<div class="bar">
  <button class="estop" onclick="estop()">E-STOP (TORQUE OFF)</button>
  <button id="teleopBtn" onclick="toggleTeleop()">Teleop Reset: OFF</button>
  <button id="dryBtn" onclick="toggleDry()">DRY RUN: ON (Safe, No Motion)</button>
  <button class="step" onclick="stepChunk()">Step 1 Chunk</button>
  <button class="go" id="runBtn" onclick="toggleRun()">Auto Run: OFF</button>
  <button id="cutBtn" onclick="toggleCutout()">Side BG Cutout: ON</button>
  <button id="modeBtn" onclick="toggleClickMode()">Click sets: GREEN CROSSHAIR (Source)</button>
</div>
<div class="bar mono">
  <span id="info">Loading...</span>
</div>
<div class="grid">
  <div class="panel">
    <div style="margin-bottom:4px"><b>Warped Top (480×480) — Left-click Source / Right-click Goal</b></div>
    <img id="topImg" src="/img/top">
  </div>
  <div class="panel">
    <div style="margin-bottom:4px"><b>Side (D415 + Depth BG Cutout)</b></div>
    <img id="sideImg" src="/img/side">
    <div style="margin:8px 0 4px 0"><b>Hand (Wrist RGB)</b></div>
    <img id="handImg" src="/img/hand">
  </div>
</div>
<script>
let clickMode = 'src';
let state = {};

document.getElementById('topImg').addEventListener('click', (ev) => sendClick(ev, clickMode));
document.getElementById('topImg').addEventListener('contextmenu', (ev) => { ev.preventDefault(); sendClick(ev, 'dst'); });

async function sendClick(ev, which) {
  const r = ev.target.getBoundingClientRect();
  const u = Math.round((ev.clientX - r.left) * 480 / r.width);
  const v = Math.round((ev.clientY - r.top) * 480 / r.height);
  await fetch('/api/target', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({which, u, v})});
  refresh();
}
function toggleClickMode() {
  clickMode = clickMode === 'src' ? 'dst' : 'src';
  document.getElementById('modeBtn').textContent = clickMode === 'src'
    ? 'Click sets: GREEN CROSSHAIR (Source)' : 'Click sets: BLUE CIRCLE (Goal)';
}
async function estop() { await fetch('/api/estop', {method:'POST'}); refresh(); }
async function toggleTeleop() { await fetch('/api/teleop', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({enabled: !state.teleop})}); refresh(); }
async function toggleDry() { await fetch('/api/config', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({dry_run: !state.dry_run})}); refresh(); }
async function toggleCutout() { await fetch('/api/config', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({side_cutout: !state.side_cutout})}); refresh(); }
async function stepChunk() { await fetch('/api/step_chunk', {method:'POST'}); refresh(); }
async function toggleRun() { await fetch('/api/config', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({auto_run: !state.auto_run})}); refresh(); }

document.addEventListener('keydown', (e) => { if (e.code === 'Space') { e.preventDefault(); estop(); } });

async function refresh() {
  try {
    state = await fetch('/api/state').then(r => r.json());
    document.getElementById('teleopBtn').textContent = state.teleop ? 'Teleop Reset: ON (Move Leader)' : 'Teleop Reset: OFF';
    document.getElementById('teleopBtn').style.background = state.teleop ? '#7c3aed' : '#222731';
    document.getElementById('dryBtn').textContent = state.dry_run ? 'DRY RUN: ON (Safe, No Motion)' : 'LIVE TORQUE: ARMED (50% Cap)';
    document.getElementById('dryBtn').style.background = state.dry_run ? '#222731' : '#b45309';
    document.getElementById('runBtn').textContent = state.auto_run ? 'Auto Run: ON' : 'Auto Run: OFF';
    document.getElementById('cutBtn').textContent = state.side_cutout ? 'Side BG Cutout: ON' : 'Side BG Cutout: OFF';
    document.getElementById('info').textContent =
      `FK=${JSON.stringify(state.fk_mm)} | src=${JSON.stringify(state.src_uv)} dst=${JSON.stringify(state.dst_uv)} | ` +
      `last_lat=${state.last_lat_ms ?? '-'}ms | floor_clamps=${state.floor_clamps} | msg=${state.msg}`;
  } catch (e) {}
}
setInterval(() => {
  const t = Date.now();
  document.getElementById('topImg').src = '/img/top?t=' + t;
  document.getElementById('sideImg').src = '/img/side?t=' + t;
  document.getElementById('handImg').src = '/img/hand?t=' + t;
  refresh();
}, 250);
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--homography", type=Path, default=Path.home() / "so101-lab/calibration/latest_top_homography.json")
    ap.add_argument("--calib", type=Path, default=Path.home() / "so101-lab/calibration/follower_arm_2026-12-05.json")
    ap.add_argument("--leader-calib", type=Path, default=Path.home() / "so101-lab/calibration/leader_arm_2026-12-05.json")
    ap.add_argument("--xml", type=Path, default=Path.home() / "so101-lab/assets/so101/menagerie/so101.xml")
    ap.add_argument("--horizon", type=int, default=25)
    ap.add_argument("--hz", type=float, default=30.0)
    ap.add_argument("--max-step-deg", type=float, default=6.0)
    ap.add_argument("--torque-pct", type=int, default=50)
    ap.add_argument("--http-port", type=int, default=18786)
    args = ap.parse_args()

    hdata = json.loads(args.homography.read_text())
    H_top = np.array(hdata["H_raw_to_topdown"], dtype=np.float64)
    kin = SafetyKinematics(args.xml, args.calib, floor_z_m=0.005)
    port = find_serial_port(FOLLOWER_SERIAL, "/dev/ttyACM0")
    bus = SafeSTS3215(port)
    bus.disable_torque_all()
    bus.set_torque_limit_pct(args.torque_pct)
    teleop = TeleopHelper(bus, kin.cal, args.leader_calib)
    cams = RigCameras(H_top, topdown_size=int(hdata.get("topdown_size", 480)))
    policy = PolicyWrapper(args.checkpoint, args.device)

    ctl = {
        "dry_run": True,
        "auto_run": False,
        "step_once": False,
        "src_uv": None,
        "dst_uv": None,
        "last_lat_ms": None,
        "floor_clamps": 0,
        "fk_mm": None,
        "msg": "Ready (DRY RUN ON — click source & goal on Top, then Step 1 Chunk)",
    }
    lock = threading.Lock()
    running = [True]

    def worker():
        dt = 1.0 / args.hz
        prefetch_thr: threading.Thread | None = None
        prefetch_res: dict = {}

        def _start_prefetch(src_uv_p, dst_uv_p):
            res: dict = {"chunk": None, "lat": None, "err": None}

            def _run():
                try:
                    t_cur = bus.read_positions_ticks()
                    im_cur = cams.snapshot()
                    if im_cur is None:
                        return
                    im_cur["top"] = annotate_top(im_cur["top"], src_uv_p, dst_uv_p, draw_reach=False)
                    t0_p = time.perf_counter()
                    res["chunk"] = policy.predict(im_cur, kin.ticks_to_m100(t_cur))
                    res["lat"] = round((time.perf_counter() - t0_p) * 1000.0, 1)
                except Exception as e:
                    res["err"] = e

            th = threading.Thread(target=_run, daemon=True)
            th.start()
            return th, res

        while running[0]:
            try:
                ticks = bus.read_positions_ticks()
                xyz = kin.fk_xyz(ticks)
                with lock:
                    ctl["fk_mm"] = [round(float(v) * 1000.0, 1) for v in xyz]
                    do_step = ctl["step_once"] or ctl["auto_run"]
                    ctl["step_once"] = False
                    dry = ctl["dry_run"]
                    auto_now = ctl["auto_run"]
                    src_uv, dst_uv = ctl["src_uv"], ctl["dst_uv"]
                if teleop.enabled or not do_step:
                    prefetch_thr = None
                    prefetch_res = {}
                    time.sleep(0.04)
                    continue
                if src_uv is None or dst_uv is None:
                    prefetch_thr = None
                    prefetch_res = {}
                    with lock:
                        ctl["auto_run"] = False
                        ctl["msg"] = "Set BOTH green crosshair (left-click) and blue circle (right-click) first!"
                    continue

                # Consume prefetched chunk if ready (0ms pause between chunks in Auto Run!)
                chunk = None
                lat = None
                if prefetch_thr is not None:
                    prefetch_thr.join(timeout=2.0)
                    if prefetch_res.get("err") is not None:
                        raise prefetch_res["err"]
                    chunk = prefetch_res.get("chunk")
                    lat = prefetch_res.get("lat")
                    prefetch_thr = None
                    prefetch_res = {}

                if chunk is None:
                    imgs = cams.snapshot()
                    if imgs is None:
                        time.sleep(0.05)
                        continue
                    imgs["top"] = annotate_top(imgs["top"], src_uv, dst_uv, draw_reach=False)
                    state_m100 = kin.ticks_to_m100(ticks)
                    t0 = time.perf_counter()
                    chunk = policy.predict(imgs, state_m100)
                    lat = round((time.perf_counter() - t0) * 1000.0, 1)

                if dry:
                    tgt_ticks = kin.m100_to_ticks(chunk[min(9, len(chunk) - 1)])
                    tgt_xyz = np.round(kin.fk_xyz(tgt_ticks) * 1000.0, 1).tolist()
                    with lock:
                        ctl["last_lat_ms"] = lat
                        ctl["msg"] = f"DRY RUN ok ({lat}ms): step+10 FK target={tgt_xyz}mm grip={chunk[0,5]:.1f}"
                    time.sleep(0.20)
                    continue

                bus.set_torque_limit_pct(args.torque_pct)
                cur = ticks.copy()
                clamps = 0
                prefetch_at = max(1, args.horizon - 7)  # ~233ms before chunk end > ~175ms bf16 infer
                for idx_a, a in enumerate(chunk[: args.horizon]):
                    with lock:
                        if ctl["dry_run"] or teleop.enabled:
                            prefetch_thr = None
                            prefetch_res = {}
                            break
                        still_auto = ctl["auto_run"]
                        s_uv, d_uv = ctl["src_uv"], ctl["dst_uv"]
                    if still_auto and idx_a == prefetch_at and prefetch_thr is None and s_uv is not None and d_uv is not None:
                        prefetch_thr, prefetch_res = _start_prefetch(s_uv, d_uv)
                    tgt = kin.m100_to_ticks(a)
                    safe, hit_floor = kin.filter_safe_ticks(cur, tgt, args.max_step_deg)
                    if hit_floor:
                        clamps += 1
                    bus.write_goal_positions_ticks(safe)
                    cur = safe
                    time.sleep(dt)
                with lock:
                    ctl["last_lat_ms"] = lat
                    ctl["floor_clamps"] += clamps
                    ctl["msg"] = f"Executed {args.horizon} steps @ {args.hz:.0f}Hz ({lat}ms bf16 infer, {clamps} floor clamps)"
            except Exception as exc:
                prefetch_thr = None
                prefetch_res = {}
                bus.disable_torque_all()
                with lock:
                    ctl["auto_run"] = False
                    ctl["dry_run"] = True
                    ctl["msg"] = f"SAFETY STOP: {exc}"
                time.sleep(0.2)

    threading.Thread(target=worker, daemon=True).start()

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
            p = urlparse(self.path).path
            if p == "/":
                self._send(HTML_PAGE.encode(), "text/html; charset=utf-8")
                return
            if p.startswith("/img/"):
                cam = p.split("/")[-1]
                im = cams.get_cam(cam)
                if im is None:
                    im = np.zeros((480, 480 if cam == "top" else 640, 3), dtype=np.uint8)
                if cam == "top":
                    with lock:
                        im = annotate_top(im, ctl["src_uv"], ctl["dst_uv"], draw_reach=True)
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
                self._send(buf.tobytes() if ok else b"", "image/jpeg")
                return
            if p == "/api/state":
                with lock:
                    payload = {**ctl, "side_cutout": cams.use_side_cutout, "teleop": teleop.enabled}
                self._send(json.dumps(payload).encode(), "application/json")
                return
            self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

        def do_POST(self):
            p = urlparse(self.path).path
            n = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(n).decode()) if n > 0 else {}
            if p == "/api/estop":
                teleop.set_enabled(False)
                bus.disable_torque_all()
                with lock:
                    ctl["auto_run"] = False
                    ctl["step_once"] = False
                    ctl["dry_run"] = True
                    ctl["msg"] = "E-STOPPED (all servo torque OFF)"
                self._send(b'{"ok":true}', "application/json")
                return
            if p == "/api/teleop":
                on = bool(data.get("enabled", False))
                if on:
                    with lock:
                        ctl["auto_run"] = False
                        ctl["step_once"] = False
                        ctl["dry_run"] = True
                res = teleop.set_enabled(on)
                with lock:
                    ctl["msg"] = "Teleop Reset ON (move Leader arm)" if res.get("teleop") else (res.get("error") or "Teleop Reset OFF")
                self._send(json.dumps(res).encode(), "application/json")
                return
            if p == "/api/target":
                uv = [int(data["u"]), int(data["v"])]
                with lock:
                    if data.get("which") == "dst":
                        ctl["dst_uv"] = uv
                    else:
                        ctl["src_uv"] = uv
                self._send(b'{"ok":true}', "application/json")
                return
            if p == "/api/step_chunk":
                with lock:
                    ctl["step_once"] = True
                self._send(b'{"ok":true}', "application/json")
                return
            if p == "/api/config":
                with lock:
                    if "dry_run" in data:
                        ctl["dry_run"] = bool(data["dry_run"])
                        if ctl["dry_run"]:
                            ctl["auto_run"] = False
                            bus.disable_torque_all()
                    if "auto_run" in data:
                        ctl["auto_run"] = bool(data["auto_run"])
                    if "side_cutout" in data:
                        cams.use_side_cutout = bool(data["side_cutout"])
                self._send(b'{"ok":true}', "application/json")
                return
            self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

    srv = ThreadingHTTPServer(("0.0.0.0", args.http_port), Handler)
    print(f"[deploy] Open http://<robot-laptop-ip>:{args.http_port}/ (DRY RUN ON)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        running[0] = False
        srv.server_close()
        teleop.close()
        cams.close()
        bus.close()


if __name__ == "__main__":
    main()
