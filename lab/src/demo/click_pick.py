"""Local, interactive SO-101 pick-and-place in the lab's MuJoCo environment."""

import argparse
import base64
import hmac
import json
import logging
import os
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Queue
from secrets import randbits
from threading import Lock, Thread

import cv2
import numpy as np

from src.common import target_prompt
from src.control.fsm import Decision, Phase
from src.control.policy import PolicyRunner
from src.control.run_sim import SimExecutor
from src.perception.canonical_view import CanonicalView
from src.perception.detector import GTDetector
from src.sim.env import SO101Env
from src.sim.geometry import exposed
from src.sim.randomizer import SCATTER_CAPACITY

FILES = {
    "/": ("click_pick.html", "text/html; charset=utf-8"),
    "/style.css": ("click_pick.css", "text/css; charset=utf-8"),
    "/app.js": ("click_pick.js", "text/javascript; charset=utf-8"),
}
DEFAULT_SEED = 91005
DEFAULT_COUNT = 4
DEFAULT_TRIAL_STEPS = 360
MAX_TRIAL_STEPS = 3600
MAX_FLOW_STEPS = 100
BOX_BRICKS = {"brick_2x2": 1.0, "brick_2x4": 1.0}
logger = logging.getLogger(__name__)


def jpeg(image):
    ok, encoded = cv2.imencode(
        ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80]
    )
    if not ok:
        raise RuntimeError("Could not encode camera frame")
    return base64.b64encode(encoded).decode("ascii")


class Simulation:
    def __init__(self, checkpoint, dino_ir=None, dino_device="GPU", wrist="grayscale", device="auto", flow_steps=None, *, image_codec=None, inference_horizon=10):
        self.checkpoint = checkpoint
        self.image_codec = image_codec
        self.inference_horizon = inference_horizon
        self.flow_steps=flow_steps;self.dino_ir=dino_ir;self.dino_device=dino_device;self.wrist=wrist;self.device=device;self.reference_crops=[];self.enroll_seen=set();self.memory=None
        # A separate, straight-down view for selection. Policy inputs use the calibrated cameras.
        import mujoco as mj

        self.overhead = mj.MjvCamera()
        self.overhead.lookat[:] = (0.22, 0.0, 0.0)
        self.overhead.distance = 0.50
        self.overhead.azimuth = 180
        self.overhead.elevation = -90
        self.overhead.orthographic = True
        self.lock = Lock()
        self.commands = Queue()
        self.state = {
            "phase": "loading",
            "instance": f"{randbits(64):016x}",
            "revision": 0,
            "generation": 0,
            "seed": DEFAULT_SEED,
            "count": DEFAULT_COUNT,
            "mixed_bricks": False,
            "max_steps": DEFAULT_TRIAL_STEPS,
            "flow_steps": flow_steps,
            "max_trial_steps": MAX_TRIAL_STEPS,
            "max_flow_steps": MAX_FLOW_STEPS,
            "targets": [],
            "trials": [],
            "selected": None,
            "enrollment_enabled": bool(dino_ir),
            "enrollment_count": 0,
            "message": "Loading SmolVLA and MuJoCo…",
        }
        self.hit_map = None

    def publish(self, **changes):
        with self.lock:
            self.state = {
                **self.state,
                **changes,
                "revision": self.state["revision"] + 1,
            }

    def submit(self, path, request):
        with self.lock:
            if self.state["phase"] in {"running", "loading"}:
                return "Wait for the current simulation action to finish."
            if request.get("generation") != self.state["generation"]:
                return "The scene changed. Try again on the current view."
            if path in {"/api/reset", "/api/randomize"}:
                count = request.get("count")
                mixed_bricks = request.get("mixed_bricks", self.state["mixed_bricks"])
                seed = randbits(32) if path == "/api/randomize" else request.get("seed")
                if type(count) is not int or not 1 <= count <= SCATTER_CAPACITY:
                    return f"Choose between 1 and {SCATTER_CAPACITY} bricks."
                if type(seed) is not int or not 0 <= seed < 2**32:
                    return "Enter a seed between 0 and 4294967295."
                if type(mixed_bricks) is not bool:
                    return "Mixed bricks must be on or off."
                self.state = {
                    **self.state,
                    "seed": seed,
                    "count": count,
                    "mixed_bricks": mixed_bricks,
                    "phase": "loading",
                    "selected": None,
                    "message": "Resetting the scene…",
                    "targets": [],
                    "generation": self.state["generation"] + 1,
                    "revision": self.state["revision"] + 1,
                }
                self.commands.put(("reset", (seed, count, mixed_bricks)))
                return None

            if self.state["phase"] != "ready":
                return "Reset the scene before picking again."
            x, y = request.get("x"), request.get("y")
            if not all(
                type(coord) in (int, float) and 0 <= coord < 1 for coord in (x, y)
            ):
                return "Click inside the overhead view."
            h, w = self.hit_map.shape
            index = int(self.hit_map[int(y * h), int(x * w)])
            if index == 0:
                return "Click directly on a visible brick."
            target = self.state["targets"][index - 1]
            if path=="/api/enroll_object":
                if not self.dino_ir:return "Start with --dino-ir to enable enrollment."
                if request.get('confirm_normal') is not True:return "Confirm that this is a normal reference object."
                if len(self.reference_crops)>=10:return "Reference bank already has 10 crops; restart to enroll a different object type."
                self.state={**self.state,"phase":"loading","revision":self.state["revision"]+1,"message":"Capturing normal reference…"}
                self.commands.put(("enroll",target));return None
            max_steps = request.get("max_steps", self.state["max_steps"])
            flow_steps = request.get("flow_steps", self.state["flow_steps"])
            if type(max_steps) is not int or not 1 <= max_steps <= MAX_TRIAL_STEPS:
                return f"Enter a trial step limit between 1 and {MAX_TRIAL_STEPS}."
            if type(flow_steps) is not int or not 1 <= flow_steps <= MAX_FLOW_STEPS:
                return f"Enter flow steps between 1 and {MAX_FLOW_STEPS}."
            self.state = {
                **self.state,
                "phase": "running",
                "selected": target["label"],
                "max_steps": max_steps,
                "flow_steps": flow_steps,
                "tick": 0,
                "fsm_phase": "SORT",
                "chunk_latency_ms": None,
                "inferring": False,
                "message": f"Picking brick {target['label']}…",
                "revision": self.state["revision"] + 1,
            }
            self.commands.put(("pick", (target, max_steps, flow_steps)))
            return None

    def run(self):
        # Keep rendering and all MuJoCo state on the thread that owns the EGL context.
        env = None
        try:
            import torch

            torch.set_num_threads(min(12, os.cpu_count() or 4))
            cv2.setNumThreads(1)
            gpu_available = torch.cuda.is_available()
            if self.device == "cuda" and not gpu_available:
                raise RuntimeError("GPU inference requested, but PyTorch cannot access a GPU")
            dev = ("cuda" if gpu_available else "cpu") if self.device == "auto" else self.device
            self.runner = PolicyRunner(
                self.checkpoint, device=dev, self_contained=True,
                flow_steps=self.flow_steps, image_codec=self.image_codec,
            )
            if self.inference_horizon > self.runner.cfg.chunk_size:
                raise ValueError("The inference horizon exceeds the checkpoint's action chunk size")
            self.runner.cfg.n_action_steps = max(self.runner.cfg.n_action_steps, self.inference_horizon)
            self.publish(flow_steps=self.flow_steps or self.runner.cfg.num_steps)
            if self.dino_ir:
                from src.perception.inspection_planner import PatchMemory,DinoOVEncoder
                self.memory=PatchMemory(DinoOVEncoder(self.dino_ir,self.dino_device))
            env = SO101Env(dr_profile="nominal", held_out=True,wrist_color_mode=self.wrist)
            self.mixed_kinds = env.cfg["brick"]["kinds"]
            scene = (DEFAULT_SEED, DEFAULT_COUNT, False)
            while True:
                try:
                    self.reset(env, scene)
                except Exception:
                    logger.exception("Could not reset the simulation")
                    self.publish(
                        phase="error",
                        message="Could not load the scene. Try resetting.",
                    )
                command, value = self.commands.get()
                while command=="enroll":
                    try:self.enroll(env,value)
                    except Exception as exc:self.publish(phase="ready",message=str(exc))
                    command,value=self.commands.get()
                if command == "stop":
                    return
                if command == "reset":
                    scene = value
                    continue
                try:
                    self.pick(env, *value)
                except Exception:
                    logger.exception("Pick failed")
                    self.publish(
                        phase="error",
                        message="The simulation stopped. Reset to try again.",
                    )
                command, value = self.commands.get()
                if command == "stop":
                    return
                scene = value
        except Exception:
            logger.exception("Could not initialize the simulation")
            self.publish(
                phase="error",
                message="Could not load MuJoCo or SmolVLA. Check the server log.",
            )
        finally:
            if env is not None:
                env.close()

    def camera_frames(self, env):
        frames = {}
        for name in ("overhead", "wrist", "inspect"):
            camera = self.overhead if name == "overhead" else name
            env.renderer.update_scene(env.data, camera=camera)
            rgb = env.renderer.render()
            if name == "wrist" and env.wrist_color_mode == "grayscale":
                rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
            frames[name] = jpeg(rgb)
        return frames

    def reset(self, env, scene):
        seed, count, mixed_bricks = scene
        env.cfg["brick"]["kinds"] = self.mixed_kinds if mixed_bricks else BOX_BRICKS
        obs, _ = env.reset(seed=seed, options={"task": 2, "brick_count": count})
        top = CanonicalView(**env.cfg["canonical_view"]).render(
            obs["observation.images.top"], obs["top_depth"], obs["top_K"], obs["top_T"],
        )
        env.renderer.update_scene(env.data, camera=self.overhead)
        overhead = jpeg(env.renderer.render())
        env.renderer.enable_segmentation_rendering()
        try:
            seg = env.renderer.render()
        finally:
            env.renderer.disable_segmentation_rendering()
        masks = {d.source_id: d.mask for d in GTDetector(env.model).detect(seg)}
        hit_map = np.zeros(seg.shape[:2], dtype=np.uint8)
        targets = []
        h, w = hit_map.shape
        for brick in env.rnd.bricks:
            mask = masks.get(brick.name)
            if mask is None:
                continue
            y, x = np.nonzero(mask)
            nearest = int(np.argmin((x - x.mean()) ** 2 + (y - y.mean()) ** 2))
            targets.append(
                {
                    "id": brick.name,
                    "kind": brick.kind,
                    "label": chr(ord("A") + len(targets)),
                    "x": (int(x[nearest]) + 0.5) / w,
                    "y": (int(y[nearest]) + 0.5) / h,
                }
            )
            hit_map[mask] = len(targets)
        self.hit_map = hit_map
        self.publish(
            phase="ready",
            targets=targets,
            selected=None,
            tick=0,
            message="Click any visible brick in the overhead view.",
            overhead=overhead,
            top=jpeg(top),
            **{name: jpeg(obs[f"observation.images.{name}"]) for name in ("wrist", "inspect")},
        )

    def enroll(self,env,target):
        from src.perception.anomaly import crop_roi
        from src.perception.preprocess import frame_quality
        key=(env.seed_value,target['id'])
        if key in self.enroll_seen:raise ValueError('Use another normal object or randomized scene; duplicate reference rejected.')
        rgb,_,seg,_,_=env.camera('top',noise=False);mask=next((d.mask for d in GTDetector(env.model).detect(seg) if d.source_id==target['id']),None)
        if mask is None:raise ValueError('reference not visible')
        crop=crop_roi(rgb,mask);quality=frame_quality(crop)
        if not quality['accepted']:raise ValueError('Reference rejected: '+quality['reason'])
        candidate=self.reference_crops+[crop]
        if len(candidate)>=5:self.memory.fit(candidate)
        self.reference_crops=candidate;self.enroll_seen.add(key)
        self.publish(phase='ready',enrollment_count=len(candidate),message=f'{len(candidate)}/5–10 normal crops captured. '+('Reference bank fitted.' if len(candidate)>=5 else 'Randomize or select another normal object.'))
    def pick(self, env, target, max_steps, flow_steps):
        brick_id = target["id"]
        initial_z = env.brick_position(brick_id)[2]
        lift = 0.0
        start_frame = env.frame

        period = 1.0 / env.fps
        deadline = [time.monotonic()]

        def frame():
            nonlocal lift
            # Real-time pacing: one control tick per 1/fps seconds. Inference pauses
            # the sim clock, so slow chunks never get fast-forwarded afterwards.
            now = time.monotonic()
            deadline[0] = now if now - deadline[0] > 2 * period else deadline[0] + period
            if deadline[0] > now:
                time.sleep(deadline[0] - now)
            lift = max(lift, float(env.brick_position(brick_id)[2] - initial_z))
            if env.frame % 3:
                return
            self.publish(**self.camera_frames(env), tick=env.frame - start_frame)

        self.runner.rng.manual_seed(env.seed_value)
        self.runner.flow_steps = flow_steps
        executor = SimExecutor(
            env, "smolvla_multitask", self.runner, on_policy_tick=frame,
            sort_limit=max_steps, inference_horizon=self.inference_horizon,
            on_policy_observation=lambda obs: self.publish(top=jpeg(obs["observation.images.top"])),
            on_chunk=lambda tick, phase, latency: self.publish(
                tick=tick - start_frame, fsm_phase=phase,
                chunk_latency_ms=None if latency is None else round(latency * 1000),
                inferring=latency is None,
            ),
        )
        if self.memory is not None and self.memory.bank is not None:
            from src.perception.anomaly import AnomalyFusion
            executor.fusion=AnomalyFusion(self.memory,quality_guard=True)
        graph = executor.scan()
        node = next(
            (
                key
                for key, item in graph["nodes"].items()
                if item.get("source_id") == brick_id
            ),
            None,
        )
        success = False
        if node is None or "bin_good" not in graph["bins"]:
            detail = "The selected brick or destination could not be located."
        else:
            buried={b for a,relation,b in graph['edges'] if relation=='ON_TOP_OF'}
            candidates={k:v['pos_3d'] for k,v in graph['nodes'].items() if not v['missed'] and not v.get('in_bin') and k not in buried}
            if node not in candidates:
                self.publish(phase='failed',message='Target is occluded or buried; re-observe before picking.');return
            prompt = target_prompt(2, node, candidates)
            success = executor.execute(
                Decision(Phase.SORT, prompt, node, "bin_good"), graph
            )
            detail = executor.guard.fault or (
                "Placement verified"
                if success
                else f"No placement within the {max_steps}-step limit"
            )
        wrong = [
            brick.name
            for brick in env.rnd.bricks
            if brick.name != brick_id and any(env.settled_in_bin(brick.name, d) for d in env.rnd.bins)
        ]
        if wrong:
            success = False
            detail = f"Wrong brick placed: {', '.join(wrong)}"
        message = (
            "The selected brick is resting in the green receptacle."
            if success
            else detail
        )
        self.publish(
            phase="success" if success else "failed",
            message=message,
            tick=env.frame - start_frame,
            inferring=False,
            trials=[
                *self.state["trials"],
                {
                    "seed": env.seed_value,
                    "count": len(env.rnd.bricks),
                    "target": brick_id,
                    "label": target["label"],
                    "outcome": "Placed" if success else "Miss",
                    "lift_mm": round(lift * 1000, 1),
                    "reason": detail,
                    "kind": target["kind"],
                    "mixed_bricks": self.state["mixed_bricks"],
                    "max_steps": max_steps,
                    "flow_steps": flow_steps,
                },
            ],
            **self.camera_frames(env),
        )


class Handler(BaseHTTPRequestHandler):
    def authenticated(self):
        expected = self.server.authorization
        supplied = self.headers.get("Authorization", "").encode("utf-8")
        if expected is None or hmac.compare_digest(expected, supplied):
            return True
        self.send_response(HTTPStatus.UNAUTHORIZED)
        self.send_header("WWW-Authenticate", 'Basic realm="SO-101 Pick Test Bench"')
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def respond(self, status, data, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, data):
        self.respond(status, json.dumps(data).encode("utf-8"))

    def do_GET(self):
        if not self.authenticated():
            return
        path, _, query = self.path.partition("?")
        if path in FILES:
            name, content_type = FILES[path]
            self.respond(
                HTTPStatus.OK, Path(__file__).with_name(name).read_bytes(), content_type
            )
            return
        if path == "/api/state":
            with self.server.sim.lock:
                state = self.server.sim.state
            if query in (
                f"after={state['revision']}",
                f"after={state['revision']}&instance={state['instance']}",
            ):
                self.respond(HTTPStatus.NO_CONTENT, b"")
                return
            self.send_json(HTTPStatus.OK, state)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if not self.authenticated():
            return
        if self.path not in {"/api/pick", "/api/reset", "/api/randomize", "/api/enroll_object"}:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if (
                self.headers.get_content_type() != "application/json"
                or not 0 < length <= 1024
            ):
                raise ValueError
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise TypeError
        except (TypeError, ValueError):
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid request."})
            return
        error = self.server.sim.submit(self.path, payload)
        self.send_json(
            HTTPStatus.CONFLICT if error else HTTPStatus.ACCEPTED, {"error": error}
        )

    def log_message(self, fmt, *args):
        if not self.path.startswith("/api/state"):
            super().log_message(fmt, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18766)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dino-ir",type=Path);parser.add_argument("--dino-device",default="GPU");parser.add_argument("--wrist-color-mode",choices=["rgb","grayscale"],default="rgb");parser.add_argument("--device",choices=["auto","cuda","cpu"],default="auto");parser.add_argument("--flow-steps",type=int,default=None)
    parser.add_argument("--image-codec", choices=["yuv420p"])
    parser.add_argument("--inference-horizon", type=int, default=10)
    parser.add_argument(
        "--auth-file", type=Path, help="File containing one username:password line"
    )
    args = parser.parse_args()
    if args.inference_horizon < 1:
        parser.error("--inference-horizon must be positive")
    if args.flow_steps is not None and not 1 <= args.flow_steps <= MAX_FLOW_STEPS:
        parser.error(f"--flow-steps must be between 1 and {MAX_FLOW_STEPS}")
    expected = None
    if args.auth_file:
        credentials = args.auth_file.read_bytes().strip()
        username, separator, password = credentials.partition(b":")
        if not username or not separator or not password or b"\n" in credentials:
            parser.error("--auth-file must contain one nonempty username:password line")
        expected = b"Basic " + base64.b64encode(credentials)
    import socket, os
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1',args.port))==0:
            parser.error(f'Port {args.port} already in use; check ss -ltnp or stop previous click_pick server (this PID {os.getpid()})')
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.authorization = expected
        server.sim = Simulation(
            args.checkpoint.resolve(), args.dino_ir, args.dino_device,
            args.wrist_color_mode, args.device, args.flow_steps,
            image_codec=args.image_codec, inference_horizon=args.inference_horizon,
        )
        worker = Thread(target=server.sim.run, daemon=True)
        worker.start()
        print(
            f"SO-101 click-to-pick: http://127.0.0.1:{server.server_port}/", flush=True
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.sim.commands.put(("stop", None))
            worker.join(timeout=3)


if __name__ == "__main__":
    main()
