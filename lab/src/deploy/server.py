"""Path-A deploy with a web page: survey -> pick a brick and a plate -> IK approach -> VLA grasp -> IK carry -> park.

    # laptop, no hardware (the sim plays arm and cameras; scripted grasp stand-in, or the VLA on CPU/OpenVINO):
    PYTHONPATH=. MUJOCO_GL=egl SO101_SERVO_DR=real python -m src.deploy.server --backend sim --detector gt
    # rig, cameras + one joint read, nothing moves (shows the whole plan on the real images):
    python -m src.deploy.server --backend dry --device xpu
    # rig, the arm moves (step mode: every stage waits for "Continue" on the page):
    python -m src.deploy.server --backend real --device xpu --torque-pct 40 --speed 0.5

Then open http://127.0.0.1:18810/. Sequence and its origin: src/deploy/path_a.py. Backends: src/deploy/rig.py.
Session log: runs/deploy_path_a/<stamp>/{events.jsonl, survey_NN.jpg, pick_NN.json}.

Safety on the real arm: torque only on the operator's button (goal = present position first), torque cap, a per-tick
slew clamp, the calibrated tick range, a forward-kinematics floor guard every tick, FK check of every joint route,
the VLA stopped when it leaves 6 cm around the brick or goes below 4 mm, step mode on by default, Stop (holds the pose)
and E-STOP (torque off at once; the arm drops) on the page and E-STOP on Ctrl-C.
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

from src.deploy import path_a, rig
from src.deploy.rig import EStop

ROOT = Path(__file__).resolve().parents[2]
PAGE = Path(__file__).with_name("page.html")
DEFAULT_GRASP = "hf:IntelHack/so101-sorter-policies/grasp_release_smolvla_v4"
DEFAULT_PROMPT = "grasp the brick below the gripper"


def resolve_checkpoint(spec: str) -> str:
    """'hf:<org>/<repo>/<subdir>' -> local snapshot dir of that subdir; anything else is a local path."""
    if not spec.startswith("hf:"):
        return spec
    org, repo, sub = spec[3:].split("/", 2)
    from huggingface_hub import snapshot_download
    return str(Path(snapshot_download(f"{org}/{repo}", allow_patterns=[f"{sub}/*"])) / sub)


def jpeg(rgb, q=80) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes() if ok else b""


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items() if k not in ("mask", "points")}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return np.round(x.astype(float), 4).tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


class App:
    def __init__(self, a):
        self.a = a
        self.out = ROOT / "runs/deploy_path_a" / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.out.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.jobs: queue.Queue = queue.Queue()
        self.go_on = threading.Event()
        self.frames: dict[str, bytes] = {}
        self.events: list[dict] = []
        self.survey = None
        self.n_survey = self.n_pick = 0
        self.last_frame_t = 0.0
        self.st = dict(backend=a.backend, torque=False, step_mode=bool(a.step_mode), waiting=None, busy=None,
                       estopped=False, error=None, result=None, policy_ms=None, target=None, plate="bin_good",
                       grasp=None, detector=None, q=None, xyz_mm=None, floor_hits=0, ticks=0, out=str(self.out))
        self.log(f"starting backend {a.backend}")
        self.env, self.cams, self.jmap, self.world = rig.build(
            a.backend, seed=a.seed, bricks=a.bricks, cal_path=a.calib, torque_pct=a.torque_pct,
            max_step_deg=a.max_step_deg, floor_z=a.floor_z)
        self.env.on_tick = self.on_tick
        self.st["torque"] = a.backend == "sim" or a.backend == "dry"
        model = self.world.model if self.world is not None else None
        self.detector = path_a.Detector(a.detector, a.weights, conf=a.conf, device=a.det_device, model=model)
        self.st["detector"] = f"{a.detector}: {self.detector.weights}"
        self.skill = None
        if a.grasp != "none":
            ck = resolve_checkpoint(a.grasp)
            self.log(f"loading grasp VLA {ck}")
            ir = a.ir
            if ir == "auto":
                cand = Path(ck) / "openvino/model.xml"
                ir = str(cand) if cand.is_file() and a.device == "cpu" else None
            self.skill = path_a.GraspSkill(ck, a.prompt, device=a.device, state_units=a.state_units, ir=ir,
                                           ov_device=a.ov_device, image_codec=a.image_codec, jmap=self.jmap)
            self.st["grasp"] = dict(checkpoint=ck, prompt=a.prompt, units=a.state_units, backend=self.skill.backend,
                                    top_camera=self.skill.top)
        else:
            self.st["grasp"] = dict(checkpoint="none (scripted grasp only)")
        self.seq = path_a.PathA(self.env, self.cams, grasp=self.skill, speed=a.speed, vla_tries=a.vla_tries,
                                scripted_fallback=a.scripted_fallback, grasp_limit=a.grasp_limit, gate=self.gate,
                                note=self.note, log=print, relocate=self.relocate)
        self.refresh_frames(force=True)
        self.log("ready: press Survey")

    # ------------------------------------------------------------------ bookkeeping
    def log(self, msg, **kw):
        row = dict(t=datetime.now().strftime("%H:%M:%S"), msg=msg, **kw)
        print(f"[deploy] {row['t']} {msg}", flush=True)
        with self.lock:
            self.events.append(row)
            self.events = self.events[-300:]
        with open(self.out / "events.jsonl", "a") as f:
            f.write(json.dumps(jsonable(row)) + "\n")

    def note(self, event=None, **kw):
        if event:
            self.log(event)
        with self.lock:
            self.st.update(kw)

    def gate(self, stage, info=None):
        with self.lock:
            self.st["stage"] = stage
            step = self.st["step_mode"]
        self.log(f"stage {stage}", info=jsonable(info or {}))
        if not step:
            return
        self.go_on.clear()
        with self.lock:
            self.st["waiting"] = dict(stage=stage, info=jsonable(info or {}))
        try:
            while not self.go_on.wait(0.1):
                self.refresh_frames()
                if self.env.stop_flag.is_set():
                    raise EStop("stopped while waiting")
        finally:
            with self.lock:
                self.st["waiting"] = None

    def on_tick(self, env):
        if env.ticks % 3 == 0:
            self.refresh_frames()

    # ------------------------------------------------------------------ images
    def refresh_frames(self, force=False):
        now = time.time()
        if not force and now - self.last_frame_t < 0.25:
            return
        self.last_frame_t = now
        try:
            rgb, _, _ = self.cams.top()
            small = cv2.resize(rgb, (640, int(round(640 * rgb.shape[0] / rgb.shape[1]))), interpolation=cv2.INTER_AREA)
            self.frames["top"] = jpeg(self.annotate(small, rgb.shape[1]))
            self.frames["wrist"] = jpeg(cv2.resize(self.cams.wrist(), (320, 240)))
            self.frames["mirror"] = jpeg(self.env.view((480, 360)))
            q = self.env.q
            with self.lock:
                self.st.update(q=np.round(q, 3).tolist(), q_deg=np.round(np.rad2deg(q), 1).tolist(),
                               xyz_mm=np.round(self.env.xyz * 1000, 1).tolist(), floor_hits=self.env.floor_hits,
                               ticks=self.env.ticks)
        except Exception as exc:  # a missing frame must never stop the arm loop
            with self.lock:
                self.st["frame_error"] = repr(exc)

    def annotate(self, img, full_w):
        s = img.shape[1] / full_w
        h, w = img.shape[:2]
        K = self.env.top_K * (w / self.env.top_size[0])
        K[2, 2] = 1
        out = img.copy()
        arm = self.env.arm_mask((w, h))  # the mirror arm: must sit on the real arm (calibration check)
        out[arm] = (0.55 * out[arm] + 0.45 * np.array([255, 0, 255])).astype(np.uint8)
        g = path_a.project(K, self.env.top_T, self.env.xyz)
        if g is not None:
            cv2.drawMarker(out, tuple(int(v) for v in g), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
        sv = self.survey
        if sv:
            with self.lock:
                target, plate = self.st["target"], self.st["plate"]
            for role, b in sv["bins"].items():
                c = path_a.project(K, self.env.top_T, np.r_[b["pos_3d"][:2], b["rim_z"]])
                if c is not None:
                    col = (0, 120, 255) if role == plate else (200, 200, 200)
                    cv2.circle(out, tuple(int(v) for v in c), int(18 + 10 * (role == plate)), col, 2)
                    cv2.putText(out, f"{b.get('colour', '?')} {role[4:]}", (int(c[0]) - 30, int(c[1]) - 24),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
            for b in sv["bricks"]:
                x0, y0, x1, y1 = (b["box"] * s).astype(int)
                col = (0, 255, 0) if b["id"] == target else ((255, 255, 0) if b["pickable"] else (130, 130, 130))
                cv2.rectangle(out, (x0, y0), (x1, y1), col, 2 if b["id"] == target else 1)
                cv2.putText(out, b["id"], (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
                p = path_a.project(K, self.env.top_T, b["pos_3d"])
                if p is not None:  # the 3D centre the IK aims at, and its yaw
                    d = np.r_[np.cos(b["yaw"]), np.sin(b["yaw"]), 0] * .02
                    p2 = path_a.project(K, self.env.top_T, b["pos_3d"] + d)
                    cv2.circle(out, tuple(int(v) for v in p), 3, col, -1)
                    if p2 is not None:
                        cv2.line(out, tuple(int(v) for v in p), tuple(int(v) for v in p2), col, 1)
        return out

    # ------------------------------------------------------------------ jobs
    def do_survey(self):
        sv = path_a.survey(self.env, self.cams, self.detector, median_depth=self.a.backend != "sim")
        self.survey = sv
        self.n_survey += 1
        bricks = [jsonable({k: v for k, v in b.items() if k not in ("mask", "key")}) for b in sv["bricks"]]
        bins = {r: jsonable(b) for r, b in sv["bins"].items()}
        with self.lock:
            self.st["survey"] = dict(n=self.n_survey, bricks=bricks, bins=bins, ms=sv["ms"], n_raw=sv["n_raw"],
                                     top_w=int(sv["rgb"].shape[1]))
            if self.st["target"] not in {b["id"] for b in sv["bricks"]}:
                self.st["target"] = next((b["id"] for b in sv["bricks"] if b["pickable"]), None)
            if self.st["plate"] not in sv["bins"] and sv["bins"]:
                self.st["plate"] = next(iter(sv["bins"]))
        self.refresh_frames(force=True)
        cv2.imwrite(str(self.out / f"survey_{self.n_survey:02d}.jpg"),
                    cv2.cvtColor(self.annotate(sv["rgb"].copy(), sv["rgb"].shape[1]), cv2.COLOR_RGB2BGR))
        self.log(f"survey {self.n_survey}: {len(bricks)} bricks, plates {sorted(bins)}, ms {sv['ms']}",
                 bricks=[dict(id=b["id"], colour=b["colour"], pos_mm=[round(v * 1000) for v in b["pos_3d"]],
                              yaw_deg=round(np.rad2deg(b["yaw"])), depth_vs_plane_mm=round(b["depth_vs_plane_mm"], 1))
                         for b in bricks])
        return sv

    def relocate(self, node):
        sv = self.do_survey()
        near = [b for b in sv["bricks"] if np.linalg.norm(b["pos_3d"][:2] - node["pos_3d"][:2]) < 0.07]
        if not near:
            return None
        same = [b for b in near if b["colour"] == node["colour"]] or near
        best = min(same, key=lambda b: np.linalg.norm(b["pos_3d"][:2] - node["pos_3d"][:2]))
        best["id"] = node["id"]
        with self.lock:
            self.st["target"] = node["id"]
        return best

    def do_pick(self, target, plate):
        if self.survey is None:
            raise RuntimeError("survey first")
        node = next((b for b in self.survey["bricks"] if b["id"] == target), None)
        if node is None:
            raise RuntimeError(f"no brick {target} in the last survey")
        if plate not in self.survey["bins"]:
            raise RuntimeError(f"plate {plate} not seen in the last survey")
        if self.a.backend == "real" and not self.st["torque"]:
            raise RuntimeError("torque is off: press Torque on first")
        others = [b for b in self.survey["bricks"] if b is not node]
        res = self.seq.pick(node, self.survey["bins"][plate], others)
        if self.world is not None:  # sim: the truth
            names = [b.name for b in self.world.rnd.bricks]
            res["sim_truth"] = {n: dict(xyz=np.round(self.world.brick_position(n), 3).tolist(),
                                        in_plate=bool(self.world.in_bin(n, plate))) for n in names
                                if self.world.brick_position(n)[2] > -0.5}
            res["sim_success"] = any(v["in_plate"] for v in res["sim_truth"].values())
        self.n_pick += 1
        (self.out / f"pick_{self.n_pick:02d}.json").write_text(json.dumps(jsonable(res), indent=1))
        with self.lock:
            self.st["result"] = jsonable(res)
        self.log(f"pick done: grasp={res['grasp']} placed={res['placed']} in {res['seconds']} s"
                 + (f", sim says in plate: {res.get('sim_success')}" if self.world is not None else ""))
        self.do_survey()

    def worker(self):
        while True:
            try:
                job = self.jobs.get(timeout=0.2)
            except queue.Empty:
                self.refresh_frames()
                continue
            name, args = job
            with self.lock:
                self.st.update(busy=name, error=None)
            try:
                if name == "survey":
                    self.do_survey()
                elif name == "pick":
                    self.do_pick(*args)
                elif name == "ready":
                    self.seq.ready()
                elif name == "park":
                    self.seq.park()
                elif name == "gripper":
                    self.seq.calibrate_gripper()
            except EStop as exc:
                self.log(f"stopped: {exc}")
                with self.lock:
                    self.st["error"] = f"stopped: {exc}"
            except Exception as exc:
                traceback.print_exc()
                self.log(f"error in {name}: {exc}")
                with self.lock:
                    self.st["error"] = f"{name}: {exc}"
            finally:
                with self.lock:
                    self.st.update(busy=None, stage=None, waiting=None)

    # ------------------------------------------------------------------ controls (HTTP thread)
    def command(self, cmd, body):
        if cmd == "estop":
            self.env.stop_flag.set()
            self.env.arm.torque_off()
            with self.lock:
                self.st.update(estopped=True, torque=self.a.backend != "real")
            self.log("E-STOP: torque off" if self.a.backend == "real" else "E-STOP (sim/dry: run aborted)")
            return
        if cmd == "stop":
            self.env.stop_flag.set()
            self.log("stop: run aborted, the arm holds its pose")
            return
        if cmd == "continue":
            self.go_on.set()
            return
        if cmd == "step_mode":
            with self.lock:
                self.st["step_mode"] = bool(body.get("on"))
            self.go_on.set() if not body.get("on") else None
            return
        if cmd == "select":
            with self.lock:
                if "target" in body:
                    self.st["target"] = body["target"]
                if "plate" in body:
                    self.st["plate"] = body["plate"]
            return
        busy = self.st["busy"] is not None
        if cmd == "reset":
            if busy:
                raise RuntimeError("busy")
            self.env.stop_flag.clear()
            self.env.sync()
            with self.lock:
                self.st.update(estopped=False, error=None)
            self.log("reset: stop cleared, mirror synced to the arm")
            return
        if cmd in ("torque_on", "torque_off"):
            if busy:
                raise RuntimeError("busy")
            if cmd == "torque_on":
                if self.env.stop_flag.is_set():
                    raise RuntimeError("press Reset after a stop first")
                self.env.sync()
                self.env.arm.torque_on()
            else:
                self.env.arm.torque_off()
            with self.lock:
                self.st["torque"] = cmd == "torque_on" or self.a.backend != "real"
            self.log(cmd)
            return
        if cmd in ("survey", "pick", "ready", "park", "gripper"):
            if busy:
                raise RuntimeError(f"busy with {self.st['busy']}")
            if self.env.stop_flag.is_set():
                raise RuntimeError("stopped: press Reset first")
            if cmd in ("ready", "park", "gripper", "pick") and self.a.backend == "real" and not self.st["torque"]:
                raise RuntimeError("torque is off")
            args = (self.st["target"], self.st["plate"]) if cmd == "pick" else ()
            self.jobs.put((cmd, args))
            return
        raise ValueError(f"unknown command {cmd}")

    def state(self):
        with self.lock:
            return jsonable({**self.st, "events": self.events[-60:]})


def serve(app: App, port: int, host: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body: bytes, ctype: str, status=200):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                return self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            if path == "/state.json":
                return self.send(json.dumps(app.state()).encode(), "application/json")
            if path.startswith("/img/"):
                name = path[5:].split(".")[0]
                return self.send(app.frames.get(name, b""), "image/jpeg")
            self.send(b"not found", "text/plain", 404)

        def do_POST(self):
            cmd = urlparse(self.path).path.strip("/").split("/")[-1]
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            try:
                app.command(cmd, body)
                self.send(b'{"ok":true}', "application/json")
            except Exception as exc:
                self.send(json.dumps({"ok": False, "error": str(exc)}).encode(), "application/json", 409)

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    print(f"[deploy] http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{port}/", flush=True)
    srv.serve_forever()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=("sim", "dry", "real"), default="sim")
    p.add_argument("--port", type=int, default=18810)
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach the page from another machine")
    p.add_argument("--grasp", default=DEFAULT_GRASP, help="checkpoint dir, hf:<org>/<repo>/<subdir>, or none (scripted)")
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--state-units", choices=("rad", "m100"), default="rad",
                   help="rad: Peter's sim skills; m100: checkpoints trained on Studio recordings")
    p.add_argument("--device", default="cpu", help="torch device of the VLA (cpu, xpu, cuda)")
    p.add_argument("--ir", default="auto", help="OpenVINO IR of the VLA; auto = <ckpt>/openvino/model.xml on --device cpu")
    p.add_argument("--ov-device", default="CPU")
    p.add_argument("--image-codec", default=None, help="e.g. yuv420p for checkpoints trained on video frames")
    p.add_argument("--vla-tries", type=int, default=2)
    p.add_argument("--scripted-fallback", action="store_true", help="after the VLA tries, Peter's scripted grasp")
    p.add_argument("--grasp-limit", type=int, default=path_a.GRASP_LIMIT, help="control ticks per learned grasp")
    p.add_argument("--detector", choices=("yolo", "gt"), default="yolo", help="gt = sim segmentation (sim only)")
    p.add_argument("--weights", default=None, help="YOLO seg weights (default HF IntelHack/so101-brick-seg-real)")
    p.add_argument("--conf", type=float, default=0.15)
    p.add_argument("--det-device", default="cpu")
    p.add_argument("--calib", default=None, help="follower calibration json (default: the top camera json's)")
    p.add_argument("--speed", type=float, default=None, help="IK speed factor (default 1.0 sim, 0.5 dry/real)")
    p.add_argument("--max-step-deg", type=float, default=3.0, help="slew clamp per 30 Hz tick")
    p.add_argument("--floor-z", type=float, default=0.005, help="FK floor guard for the gripper frame (m)")
    p.add_argument("--torque-pct", type=int, default=40)
    p.add_argument("--step-mode", type=int, default=None, help="1: every stage waits for Continue (default on dry/real)")
    p.add_argument("--seed", type=int, default=3, help="sim scene")
    p.add_argument("--bricks", type=int, default=3, help="sim scene")
    a = p.parse_args()
    if a.detector == "gt" and a.backend != "sim":
        p.error("--detector gt only exists in sim")
    a.speed = a.speed if a.speed is not None else (1.0 if a.backend == "sim" else 0.5)
    a.step_mode = a.step_mode if a.step_mode is not None else int(a.backend != "sim")
    app = App(a)
    threading.Thread(target=app.worker, daemon=True).start()
    try:
        serve(app, a.port, a.host)
    except KeyboardInterrupt:
        pass
    finally:
        app.env.stop_flag.set()
        app.env.arm.torque_off()
        print("[deploy] exit: torque off", flush=True)


if __name__ == "__main__":
    main()
