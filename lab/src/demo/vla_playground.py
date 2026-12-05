"""Prompt playground: zero-shot community VLAs (MolmoAct2, pi0.5) driving our MuJoCo SO-101.

Runs on the Intel laptop (torch XPU). One worker thread owns MuJoCo/EGL and the models; the HTTP
handler only queues commands and serves the latest state (JPEG frames, latency, joint traces).

Joint conventions: our MJCF is so101_new_calib, so new-LeRobot degrees = rad2deg(q).
- "m100": LeRobot RANGE_M100_100 with the hackathon follower calibration (pi0.5 SO-101 fine-tunes).
- "old_deg": pre-PR#777 SO-100 degrees (MolmoAct2 SO100_101 mixture): lift_old = 90 - lift, elbow_old = elbow + 90.
- "deg": new-LeRobot degrees (use_degrees=True).
The gripper is 0 (closed) .. 100 (open) linear over the sim gripper range in every convention.
"""
import argparse
import base64
import json
import logging
import os
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread

import cv2
import numpy as np

log = logging.getLogger("vla_playground")
MODELS_DIR = Path(os.environ.get("SO101_MODELS", Path.home() / "so101-models"))
from src.control.lerobot_units import to_model, to_sim  # noqa: E402
from src.sim.brick_colors import color_name  # noqa: E402

PRESETS = {
    "molmoact2": dict(label="MolmoAct2 SO100/101 (allenai)", path="MolmoAct2-SO100_101", convention="old_deg", horizon=15, steps=10),
}

def jpeg(rgb, q=80):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf).decode() if ok else None


class MolmoAct2:
    def __init__(self, path, device):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch, self.device = torch, device
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16).to(device).eval()

    def __call__(self, images, task, state, steps):
        from PIL import Image
        t = self.torch
        with t.inference_mode(), t.autocast(self.device.split(":")[0], dtype=t.bfloat16):
            out = self.model.predict_action(
                processor=self.processor, images=[Image.fromarray(images["top"]), Image.fromarray(images["wrist"])],
                task=task, state=state, norm_tag="so100_so101_molmoact2", inference_action_mode="continuous",
                enable_depth_reasoning=False, num_steps=steps, normalize_language=True, enable_cuda_graph=False)
        a = out.actions
        a = a.float().cpu().numpy() if hasattr(a, "cpu") else np.asarray(a, float)
        return a.reshape(-1, a.shape[-1])[:, :6]


class LeRobotPolicy:
    """Any LeRobot 0.7 checkpoint with 6-D state/action; images are matched by key order (top, wrist)."""

    def __init__(self, path, device):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        self.torch, self.device = torch, device
        self.cfg = PreTrainedConfig.from_pretrained(path)
        self.cfg.device = device
        self.policy = get_policy_class(self.cfg.type).from_pretrained(path, config=self.cfg).to(device).eval()
        self.pre, self.post = make_pre_post_processors(self.cfg, pretrained_path=path,
                                                       preprocessor_overrides={"device_processor": {"device": device}})
        self.image_keys = list(self.cfg.image_features)

    def __call__(self, images, task, state, steps):
        t = self.torch
        batch = {"observation.state": t.as_tensor(state), "task": task}
        names = sorted(self.image_keys, key=lambda k: (0 if any(s in k for s in ("top", "base", "front")) else 1, k))
        for key, cam in zip(names, ("top", "wrist", "wrist")):
            shape = self.cfg.image_features[key].shape
            img = images[cam]
            if img.shape[:2] != tuple(shape[1:]):
                img = cv2.resize(img, (shape[2], shape[1]), interpolation=cv2.INTER_AREA)
            batch[key] = t.as_tensor(img).permute(2, 0, 1).float() / 255
        batch = self.pre(batch)
        attr = next((a for a in ("num_inference_steps", "num_steps") if hasattr(self.cfg, a)), None)
        prev = getattr(self.cfg, attr) if attr else None
        if attr and steps:
            setattr(self.cfg, attr, steps)
        try:
            with t.inference_mode():
                actions = self.policy.predict_action_chunk(batch)
        finally:
            if attr:
                setattr(self.cfg, attr, prev)
        return self.post(actions).float().cpu().numpy()[0][:, :6]


class Playground:
    def __init__(self, device):
        self.device = device
        self.lock = Lock()
        self.cmds = Queue()
        self.models = {}
        self.stop_flag = False
        self.state = dict(phase="loading", revision=0, message="Starting MuJoCo…", log=[],
                          presets={k: {kk: v for kk, v in p.items() if kk != "path"} for k, p in PRESETS.items()},
                          available=[k for k, p in PRESETS.items() if (MODELS_DIR / p["path"] / "config.json").is_file()])

    def publish(self, **kw):
        with self.lock:
            self.state = {**self.state, **kw, "revision": self.state["revision"] + 1}

    def say(self, text):
        log.info(text)
        with self.lock:
            entries = (self.state["log"] + [time.strftime("%H:%M:%S ") + text])[-40:]
        self.publish(log=entries, message=text)

    def frames(self):
        out = {}
        for cam in ("top", "wrist", "inspect"):
            self.env.renderer.update_scene(self.env.data, camera=cam)
            out[cam] = jpeg(self.env.renderer.render())
        return out

    def reset(self, seed, count, normal_only):
        cfg = self.env.cfg["brick"]
        cfg["kinds"] = {"brick_2x2": 1.0, "brick_2x4": 1.0} if normal_only else self.kinds
        self.env.reset(seed=seed, options={"task": 2, "brick_count": count})
        self.z0 = {b.name: float(self.env.brick_position(b.name)[2]) for b in self.env.rnd.bricks}
        self.publish(phase="ready", seed=seed, count=count, normal_only=normal_only, tick=0, lift_mm=0.0,
                     bricks=[{"name": b.name, "kind": b.kind, "color": color_name(self.env.model, b.name)} for b in self.env.rnd.bricks],
                     q=np.round(np.rad2deg(self.env.q), 1).tolist(), **self.frames())
        self.say(f"Scene seed {seed}: {count} bricks ({'normal only' if normal_only else 'mixed'}).")

    def model(self, name):
        if name not in self.models:
            p = PRESETS[name]
            if self.models:
                # Owner 2026-12-05: keep the shared laptop's RAM free; hold one model at a time.
                import gc
                import torch
                self.say(f"Unloading {', '.join(self.models)} to free memory…")
                self.models.clear()
                gc.collect()
                if hasattr(torch, "xpu") and torch.xpu.is_available():
                    torch.xpu.empty_cache()
            self.publish(phase="loading")
            self.say(f"Loading {p['label']} on {self.device} (first time can take a few minutes)…")
            t0 = time.time()
            cls = MolmoAct2 if name == "molmoact2" else LeRobotPolicy
            self.models[name] = cls(str(MODELS_DIR / p["path"]), self.device)
            self.say(f"Loaded {name} in {time.time() - t0:.0f} s.")
        return self.models[name]

    def run_prompt(self, req):
        name, prompt = req["model"], req["prompt"].strip()
        conv, signs = req.get("convention") or PRESETS[name]["convention"], np.array(req.get("signs") or [1] * 6, float)
        horizon, chunks, steps = int(req["horizon"]), int(req["chunks"]), int(req["steps"])
        realtime = bool(req.get("realtime", True))
        policy = self.model(name)
        self.stop_flag = False
        self.publish(phase="running", prompt=prompt, model=name)
        self.say(f"[{name}] \"{prompt}\" · {conv} · {chunks} chunks × {horizon} steps · {steps} flow steps")
        env, lat, period = self.env, [], 1.0 / self.env.fps
        for c in range(chunks):
            if self.stop_flag:
                self.say("Stopped by user.")
                break
            imgs = {}
            for cam in ("top", "wrist"):
                env.renderer.update_scene(env.data, camera=cam)
                imgs[cam] = env.renderer.render().copy()
            state = to_model(env.q, conv, signs)
            self.publish(inferring=True)
            t0 = time.perf_counter()
            raw = policy(imgs, prompt, state, steps)
            dt = time.perf_counter() - t0
            lat.append(dt)
            target = np.clip(to_sim(raw, conv, signs), *env.limits.T)
            self.publish(inferring=False, latency_ms=round(dt * 1000), chunk=c + 1,
                         model_state=np.round(state, 1).tolist(), model_action=np.round(raw[0], 1).tolist(),
                         chunk_deg=np.round(np.rad2deg(target[:horizon]), 1).tolist())
            for a in target[:horizon]:
                if self.stop_flag:
                    break
                t1 = time.monotonic()
                env.step(a)
                lift = max(0.0, *(float(env.brick_position(n)[2]) - z for n, z in self.z0.items()))
                upd = dict(tick=env.frame, lift_mm=round(lift * 1000, 1), q=np.round(np.rad2deg(env.q), 1).tolist())
                if env.frame % 2 == 0:
                    upd.update(self.frames())
                self.publish(**upd)
                if realtime:
                    time.sleep(max(0.0, period - (time.monotonic() - t1)))
        self.publish(phase="ready", **self.frames())
        if lat:
            self.say(f"Done: {len(lat)} chunks, latency median {np.median(lat) * 1000:.0f} ms "
                     f"(first {lat[0] * 1000:.0f} ms), max brick lift {self.state['lift_mm']} mm.")

    def run(self):
        from src.sim.env import SO101Env
        self.env = SO101Env(dr_profile="nominal", held_out=True, wrist_color_mode="rgb")
        self.kinds = dict(self.env.cfg["brick"]["kinds"])
        self.reset(91005, 3, True)
        while True:
            cmd, arg = self.cmds.get()
            try:
                if cmd == "reset":
                    self.reset(*arg)
                elif cmd == "run":
                    self.run_prompt(arg)
                elif cmd == "load":
                    self.model(arg)
                    self.publish(phase="ready")
            except Exception as exc:
                log.exception("command failed")
                self.publish(phase="ready", error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc()[-3000:])
                self.say(f"Error: {type(exc).__name__}: {exc}")


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        pg = self.server.pg
        path, _, query = self.path.partition("?")
        if path == "/":
            return self.send(200, Path(__file__).with_name("vla_playground.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/state":
            with pg.lock:
                st = pg.state
            if query == f"after={st['revision']}":
                return self.send(204, b"")
            return self.send(200, json.dumps(st).encode())
        self.send(404, b"{}")

    def do_POST(self):
        pg = self.server.pg
        try:
            req = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 8192)) or b"{}")
        except ValueError:
            return self.send(400, b'{"error":"bad json"}')
        if self.path == "/api/stop":
            pg.stop_flag = True
            return self.send(202, b"{}")
        busy = pg.state["phase"] in ("running", "loading")
        if busy:
            return self.send(409, json.dumps({"error": "Busy; press Stop or wait."}).encode())
        if self.path == "/api/reset":
            seed = int(req.get("seed") if req.get("seed") not in (None, "") else np.random.randint(2**31))
            pg.cmds.put(("reset", (seed, max(1, min(int(req.get("count", 3)), 8)), bool(req.get("normal_only", True)))))
        elif self.path == "/api/run":
            if req.get("model") not in PRESETS or not str(req.get("prompt", "")).strip():
                return self.send(400, b'{"error":"choose a model and type a prompt"}')
            pg.publish(phase="running")
            pg.cmds.put(("run", req))
        elif self.path == "/api/load":
            if req.get("model") not in PRESETS:
                return self.send(400, b'{"error":"unknown model"}')
            pg.publish(phase="loading")
            pg.cmds.put(("load", req["model"]))
        else:
            return self.send(404, b"{}")
        self.send(202, b"{}")

    def log_message(self, fmt, *args):
        if "/api/state" not in self.path:
            super().log_message(fmt, *args)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=18780)
    ap.add_argument("--bind", nargs="+", default=["127.0.0.1"])
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--preload", nargs="*", default=[])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pg = Playground(args.device)
    Thread(target=pg.run, daemon=True).start()
    for m in args.preload:
        pg.cmds.put(("load", m))
    servers = []
    for host in args.bind:
        srv = ThreadingHTTPServer((host, args.port), Handler)
        srv.pg = pg
        servers.append(srv)
        Thread(target=srv.serve_forever, daemon=True).start()
        print(f"VLA playground: http://{host}:{args.port}/", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
