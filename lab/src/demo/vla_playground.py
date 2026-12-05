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
import struct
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
from src.common import PROMPT_COMBINED  # noqa: E402

PRESETS = {
    "molmoact2": dict(label="MolmoAct2 SO100/101 (allenai)", path="MolmoAct2-SO100_101", convention="old_deg", horizon=15, steps=10),
    # Ours: fine-tuned on IntelHack/so101-tiny-pick50 (50 sim picks), best epoch from IntelHack/so101-tiny-pick-bench.
    "pi05_tiny": dict(label="pi0.5 · ours, 50 sim picks (epoch 4: 90% on training scenes, 15–30% on new colours)", path="tiny/pi05/best_000572/pretrained_model", convention="m100", horizon=25, steps=10),
    "molmoact2_tiny": dict(label="MolmoAct2 · ours, 50 sim picks (epoch 3, 35% in sim eval)", path="tiny/molmoact2/best_000429/pretrained_model", convention="m100", horizon=15, steps=10,
                           overrides={"checkpoint_path": "MolmoAct2-SO100_101", "enable_inference_cuda_graph": False}),
    # Overnight 2026-12-05 sim-to-real run (scripts/modal_overnight_pi05.py), epoch 1 = step 3939, Modal Volume
    # so101-sim2real-overnight. Real-aligned Build env (top-down/side/hand cams), fixed prompt; the target brick and bin
    # are given by the green crosshair / blue circle drawn on the top view. Only used in --mode pick_place.
    "pi05_deploy": dict(label="pi0.5 · overnight pick & place (epoch 1; held-out sim 60% lift, 35% place)",
                        path="overnight/pi05_deploy_003939/pretrained_model", convention="aligned", horizon=25, steps=10,
                        mode="pick_place"),
    "smolvla_tiny": dict(label="SmolVLA · ours, 50 sim picks (epoch 5, 15% in sim eval)", path="tiny/smolvla/best_000715/pretrained_model", convention="m100", horizon=25, steps=10),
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

    def __init__(self, path, device, overrides=None):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        self.torch, self.device = torch, device
        self.cfg = PreTrainedConfig.from_pretrained(path)
        self.cfg.device = device
        for key, value in (overrides or {}).items():
            if isinstance(value, str) and (MODELS_DIR / value).exists():
                value = str(MODELS_DIR / value)   # local copy instead of a Hub download
            setattr(self.cfg, key, value)
        cls = get_policy_class(self.cfg.type)
        if device.startswith("cuda") and str(getattr(self.cfg, "dtype", "")).endswith("bfloat16"):
            # Small-RAM boxes (owner laptop, iGPU with shared memory): build the module straight on the GPU in bf16
            # instead of a full fp32 CPU copy first (pi0.5 would peak at ~14 GB of host RAM).
            with torch.device(device):
                if hasattr(cls, "_convert_openpi_state_dict"):
                    self.policy = self._stream_load(cls, path)
                else:
                    self.policy = cls.from_pretrained(path, config=self.cfg)
            self.policy = self.policy.to(device).eval()
        else:
            self.policy = cls.from_pretrained(path, config=self.cfg).to(device).eval()
        self.pre, self.post = make_pre_post_processors(self.cfg, pretrained_path=path,
                                                       preprocessor_overrides={"device_processor": {"device": device}})
        self.image_keys = list(self.cfg.image_features)

    def _stream_load(self, cls, path):
        """pi0.5 loader that copies one tensor at a time (the stock one holds a full CPU copy of the 9 GB state dict)."""
        torch = self.torch
        # Build on "meta" (no memory; init would otherwise materialize ~15 GB in fp32 before its bf16 cast), then
        # allocate directly on the GPU at the final per-parameter dtypes.
        device, self.cfg.device = self.cfg.device, "meta"
        try:
            with torch.device("meta"):
                model = cls(self.cfg)
        finally:
            self.cfg.device = device
        model = model.to_empty(device=device)
        # Non-persistent buffers are not in the checkpoint: recompute them as their modules' __init__ would.
        for mod in model.modules():
            if hasattr(mod, "scalar_embed_scale") and hasattr(mod, "embed_scale"):
                mod.embed_scale.fill_(mod.scalar_embed_scale)
            if hasattr(mod, "inv_freq") and hasattr(mod, "config"):
                fn = getattr(mod, "compute_default_rope_parameters", None) if mod.rope_type == "default" else None
                if fn is None:
                    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
                    fn = ROPE_INIT_FUNCTIONS[mod.rope_type]
                inv_freq, _ = fn(mod.config, device=device)
                mod.inv_freq.copy_(inv_freq)
                mod.original_inv_freq.copy_(inv_freq)
        for name, buf in model.named_buffers():
            if name.endswith("position_ids"):
                buf.copy_(torch.arange(buf.shape[-1], device=device).expand_as(buf))
        sd = model.state_dict()
        seen = set()
        # Read tensors with plain reads into ONE reusable pinned buffer and drop the page cache behind us. Both the
        # safetensors mmap (~7 GB of pinned file pages during the GPU copies) and pageable CPU tensors (ROCm keeps
        # their staging buffers) blew a 12 GB cgroup on the 30 GB owner laptop.
        dtypes = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "I64": torch.int64,
                  "I32": torch.int32, "U8": torch.uint8, "BOOL": torch.bool}
        with open(Path(path) / "model.safetensors", "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
            header.pop("__metadata__", None)
            base = 8 + n
            buf = torch.empty(max(e - s for s, e in (v["data_offsets"] for v in header.values())), dtype=torch.uint8,
                              device="cpu", pin_memory=True)
            view = memoryview(buf.numpy())
            for key, meta in header.items():
                s, e = meta["data_offsets"]
                fh.seek(base + s)
                fh.readinto(view[: e - s])
                tensor = buf[: e - s].view(dtypes[meta["dtype"]]).reshape(meta["shape"]).to(device)
                os.posix_fadvise(fh.fileno(), base + s, e - s, os.POSIX_FADV_DONTNEED)
                for nk, value in model._convert_openpi_state_dict({key: tensor}).items():
                    if nk in sd:
                        sd[nk].copy_(value)
                        seen.add(nk)
            del view, buf
        missing = [k for k in sd if k not in seen]
        if missing:
            log.warning("stream load: %d keys not in checkpoint (e.g. %s)", len(missing), missing[:3])
        return model

    def __call__(self, images, task, state, steps):
        t = self.torch
        batch = {"observation.state": t.as_tensor(state), "task": task}
        if all(k.split(".")[-1] in images for k in self.image_keys):   # aligned checkpoints: top/side/hand by name
            pairs = [(k, k.split(".")[-1]) for k in self.image_keys]
        else:
            names = sorted(self.image_keys, key=lambda k: (0 if any(s in k for s in ("top", "base", "front")) else 1, k))
            pairs = list(zip(names, ("top", "wrist", "wrist")))
        for key, cam in pairs:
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
    def __init__(self, device, held_out=True, scenes=(), mode="prompt"):
        self.device, self.held_out, self.mode = device, held_out, mode
        self.src = self.dst = None
        self.lock = Lock()
        self.cmds = Queue()
        self.models = {}
        self.stop_flag = False
        self.state = dict(phase="loading", revision=0, message="Starting MuJoCo…", log=[],
                          mode=mode, prompt_fixed=PROMPT_COMBINED if mode == "pick_place" else None,
                          cam_labels=(["top-down view with markers (model input)", "hand camera (model input)", "side camera (model input)"]
                                      if mode == "pick_place" else None),
                          presets={k: {kk: v for kk, v in p.items() if kk not in ("path", "overrides")} for k, p in PRESETS.items()
                                   if p.get("mode", "prompt") == mode},
                          palette="held-out colours (purple/teal)" if held_out else "training colours (red/blue/yellow/green)",
                          scenes=list(scenes),
                          available=[k for k, p in PRESETS.items() if (MODELS_DIR / p["path"] / "config.json").is_file()
                                     and p.get("mode", "prompt") == mode])

    def publish(self, **kw):
        with self.lock:
            self.state = {**self.state, **kw, "revision": self.state["revision"] + 1}

    def say(self, text):
        log.info(text)
        with self.lock:
            entries = (self.state["log"] + [time.strftime("%H:%M:%S ") + text])[-40:]
        self.publish(log=entries, message=text)

    def aligned_images(self):
        from src.sim.real_align import render_aligned_cameras
        return render_aligned_cameras(self.env, bg_mode="cutout", src_xy=self.src_xy, dst_xy=self.dst_xy)

    def frames(self):
        if self.mode == "pick_place":
            im = self.aligned_images()
            return {"top": jpeg(im["top"]), "wrist": jpeg(im["hand"]), "inspect": jpeg(im["side"])}
        out = {}
        for cam in ("top", "wrist", "inspect"):
            self.env.renderer.update_scene(self.env.data, camera=cam)
            out[cam] = jpeg(self.env.renderer.render())
        return out

    def reset_pick_place(self, seed, count):
        """Real-aligned Build scene exactly as scripts/gen_real_aligned.py builds training episodes (held_out=False)."""
        from src.sim.env import SO101Env
        from src.sim.geometry import exposed, unsorted
        from src.sim.real_align import build_aligned_cfg, paint_real_appearance
        if getattr(self, "env", None) is not None:
            self.env.close()
        cfg = build_aligned_cfg(bg_mode="cutout", cam_mode="wide", seed=seed)
        self.env = SO101Env(cfg=cfg, dr_profile="full_dr", held_out=False, wrist_color_mode="rgb",
                            cameras=("top", "inspect", "wrist"), gripper_model="flex")
        self.env.reset(seed=seed, options={"task": 2, "brick_count": count})
        paint_real_appearance(self.env, seed)
        self.z0 = {b.name: float(self.env.brick_position(b.name)[2]) for b in self.env.rnd.bricks}
        cands = exposed(self.env, unsorted(self.env)) or list(unsorted(self.env))
        self.src = cands[int(np.random.default_rng(seed).integers(len(cands)))].name if cands else None
        self.dst = str(np.random.default_rng([int(self.env.seed_value), 61]).choice(sorted(self.env.rnd.bins)))
        self.set_target(self.src, self.dst, announce=False)
        self.publish(phase="ready", seed=seed, count=count, tick=0, lift_mm=0.0, placed=False,
                     bricks=[{"name": b.name, "kind": b.kind, "color": color_name(self.env.model, b.name),
                              "exposed": b in cands} for b in self.env.rnd.bricks],
                     bins=sorted(self.env.rnd.bins), q=np.round(np.rad2deg(self.env.q), 1).tolist())
        self.say(f"Scene seed {seed}: {count} bricks. Target {self.src} → {self.dst} (change below).")

    def set_target(self, src, dst, announce=True):
        self.src, self.dst = src, dst
        self.src_xy = self.env.brick_position(src)[:2].copy() if src else None
        self.dst_xy = self.env.bin_position(dst)[:2].copy() if dst else None
        self.publish(src=src, dst=dst, **self.frames())
        if announce:
            self.say(f"Target: {src} → {dst}.")

    def reset(self, seed, count, normal_only):
        if self.mode == "pick_place":
            return self.reset_pick_place(seed, count)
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
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self.publish(phase="loading")
            self.say(f"Loading {p['label']} on {self.device} (first time can take a few minutes)…")
            t0 = time.time()
            if name == "molmoact2":
                self.models[name] = MolmoAct2(str(MODELS_DIR / p["path"]), self.device)
            else:
                self.models[name] = LeRobotPolicy(str(MODELS_DIR / p["path"]), self.device, p.get("overrides"))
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
        aligned = self.mode == "pick_place"
        if aligned:
            from src.sim.real_align import m100_from_rad, rad_from_m100
            prompt = PROMPT_COMBINED
        placed = False
        for c in range(chunks):
            if placed:
                break
            if self.stop_flag:
                self.say("Stopped by user.")
                break
            if aligned:
                imgs, state = self.aligned_images(), m100_from_rad(env.q)
            else:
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
            target = np.clip(rad_from_m100(raw) if aligned else to_sim(raw, conv, signs), *env.limits.T)
            self.publish(inferring=False, latency_ms=round(dt * 1000), chunk=c + 1,
                         model_state=np.round(state, 1).tolist(), model_action=np.round(raw[0], 1).tolist(),
                         chunk_deg=np.round(np.rad2deg(target[:horizon]), 1).tolist())
            for a in target[:horizon]:
                if self.stop_flag:
                    break
                t1 = time.monotonic()
                env.step(a, observe=not aligned)
                lift = max(0.0, *(float(env.brick_position(n)[2]) - z for n, z in self.z0.items()))
                upd = dict(tick=env.frame, lift_mm=round(lift * 1000, 1), q=np.round(np.rad2deg(env.q), 1).tolist())
                if aligned and self.src and self.dst and env.settled_in_bin(self.src, self.dst):
                    placed = True
                    upd["placed"] = True
                if env.frame % (3 if aligned else 2) == 0 or placed:
                    upd.update(self.frames())
                self.publish(**upd)
                if realtime:
                    time.sleep(max(0.0, period - (time.monotonic() - t1)))
                if placed:
                    self.say(f"Placed {self.src} in {self.dst}.")
                    break
        self.publish(phase="ready", **self.frames())
        if lat:
            self.say(f"Done: {len(lat)} chunks, latency median {np.median(lat) * 1000:.0f} ms "
                     f"(first {lat[0] * 1000:.0f} ms), max brick lift {self.state['lift_mm']} mm.")

    def run(self):
        from src.sim.env import SO101Env
        if self.mode == "pick_place":
            self.reset_pick_place(9_900_001, 3)
            return self.loop()
        self.env = SO101Env(dr_profile="nominal", held_out=self.held_out, wrist_color_mode="rgb")
        self.kinds = dict(self.env.cfg["brick"]["kinds"])
        first = self.state["scenes"][0] if self.state["scenes"] else None
        self.reset(*((first["seed"], first["count"]) if first else (91005, 3)), True)
        self.loop()

    def loop(self):
        while True:
            cmd, arg = self.cmds.get()
            try:
                if cmd == "reset":
                    self.reset(*arg)
                elif cmd == "run":
                    self.run_prompt(arg)
                elif cmd == "target":
                    self.set_target(*arg)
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
        elif self.path == "/api/target":
            names = {b["name"] for b in pg.state.get("bricks", [])}
            if req.get("src") not in names or req.get("dst") not in pg.state.get("bins", []):
                return self.send(400, b'{"error":"unknown brick or bin"}')
            pg.cmds.put(("target", (req["src"], req["dst"])))
        elif self.path == "/api/run":
            if req.get("model") not in PRESETS or not (str(req.get("prompt", "")).strip() or pg.mode == "pick_place"):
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
    ap.add_argument("--palette", choices=["heldout", "train"], default="heldout",
                    help="brick colours: 'train' = the tiny-pick50 training palette (held_out=False), 'heldout' = purple/teal")
    ap.add_argument("--mode", choices=["prompt", "pick_place"], default="prompt",
                    help="pick_place: real-aligned Build scene for the overnight pi05_deploy checkpoint (choose brick + bin)")
    ap.add_argument("--scenes-file", type=Path, help="jsonl of training episodes (seed, prompt) offered as one-click scenes")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    scenes = []
    if args.scenes_file:
        for line in args.scenes_file.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                scenes.append({"seed": e["seed"], "count": 1 + e["seed"] % 3, "prompt": e["prompt"]})  # gen_tiny_pick: count = 1 + seed % 3
    pg = Playground(args.device, held_out=args.palette == "heldout", scenes=scenes, mode=args.mode)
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
