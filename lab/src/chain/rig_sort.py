"""The sort demo as the chain's worker (owner 2026-12-05 23:20: "wrap the sort demo script as the main model for the
pipeline, it's INCREDIBLY GOOD").

The worker is Peter's real-arm script itself, `~/smolvla_grasp_test.py -c s4 --go --sort` (started by `~/sort_demo`;
origin/peter-dev so101-lab/scripts/), not a re-implementation: its main() runs unchanged in a thread of the chain
server, with its own driver, cameras, fitted top map, IK start, s4 grasp and release, retries, rescue close, script
lift and release fallback. The chain only steers it from outside, through the script's module globals:

  which brick   ik_start.find_bricks is wrapped: while no task is queued it returns nothing (the script waits at its
                survey pose, as it does for an empty table); with a task queued it returns only the task's brick
                (same colour, nearest to where the chain's world has it)
  which plate   smolvla_grasp_test.BIN_OF_BRICK = {that colour: the task's plate}; ik_teacher_lib.find_plates is
                wrapped to show only that plate, or none for a pick without a goal (the script then puts it back)
  what happens  the script's print() and its web view (arm_view.ViewServer: update/note) are replaced by hooks: every
                line becomes a chain event, the camera pictures become chain frames, and the outcome lines ("GOT THE
                BRICK", "missed", "released into the ... plate", "putting the brick back", "every brick left had")
                end the chain's pick and place
  stop          a hook raises KeyboardInterrupt in the script's thread (its own Ctrl+C path: it parks the arm); the
                next task starts main() again (the policy stays loaded)

The world (bricks and plates for the planner and the page) comes from the same detections the script makes, in its
own fitted map (x from the base's turning axis, y to the left, metres). The planner picture is the script's table
view with the chain's IDs drawn in.

`fake=True` runs it all without arm or cameras, with the fakes of origin/peter-dev scripts/grasp_flow_test.py (an FK
arm whose jaws stop on a brick at 17 when closed low, a still top picture, a scripted policy).
"""
from __future__ import annotations

import builtins
from collections import deque
import importlib
import logging
import os
import re
import sys
import threading
import time
import types
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("chain.sort")

PLATE_OF = {"green": "green", "pink": "pink", "cyan": "cyan", "blue": "cyan"}     # chain colour -> script plate colour
STILL_WORLD_S = 1.0                                                               # world refresh while idle


def _rig_error_base():
    try:
        from src.chain.rig_real import RigError
        return RigError
    except Exception:
        return RuntimeError


class SortError(_rig_error_base()):
    """A failed attempt the chain handles like any rig error (the watchdog, then Gemma, decide what's next)."""


LOST_AFTER_S = 5.0     # a missed brick not seen again near its place this long: give up on it (was 15 s: 04:29 the
                       # run stood 15 s after every miss that pushed the brick away; the script looks ~1 per second)


class _Stop(BaseException):
    pass


# Grasp/release checkpoints the sort script can run (its `-c`; checkpoint_path accepts a short name or a folder).
# GRAB+ (2026-12-06): s4 trained on with 1x2 / 1x4 / 2x2 plates, bricks on their side, everywhere the arm reaches and
# tight spots (Modal run sk1_grabplus_all_s4init_26k), same inputs, outputs and prompts as s4. Sim grid eval, same
# 108 trials: grasp 78 % vs s4 43 % (step 10000). Not tried on the real arm yet.
CHECKPOINTS = {"s4": ("s4", "s4"), "grabplus": ("~/so101-models/grabplus_latest", "GRAB+")}


def ckpt_label(ckpt: str) -> str:
    return next((lab for c, lab in CHECKPOINTS.values() if c == ckpt), Path(ckpt).name)


class SortRig:
    ladder = ("policy",)               # the script retries a missed brick itself (MAX_TRIES)
    pick_budget = 10 ** 6              # the chain's watchdog never aborts the script: it has its own rules
    fuse_pick_place = True             # the script carries right after its grasp: it needs the plate with the brick
    fps = 30
    live_frames = True                 # the chain refreshes the page's frames while idle
    publish_every = 1                  # on_step comes every 0.25 s from _wait: publish the frames each time

    def __init__(self, on_step, *, script_dir: str | None = None, fake: bool = False, extra=(), device: str = "xpu",
                 top_still: str | None = None, hand_still: str | None = None,
                 inspect_cls: str | None = None, inspect_patchcore: str | None = None, detector_device: str = "auto",
                 inspect_device: str = "auto", residual_gain: float = 0.6, checkpoint: str = "s4"):
        self.on_step = on_step
        # the grasp/release checkpoint the script loads (`-c`): "s4", "grabplus" (~/so101-models/grabplus_latest,
        # scripts/pull_grabplus.sh) or a folder with config.json
        self.checkpoint = CHECKPOINTS.get(checkpoint, (checkpoint,))[0]
        # Grasp residual (2026-12-06): 42 real s4 grasps closed 12 mm short in x on average (hits and misses alike;
        # in sim s4 closes centred, so it is a sim-to-real offset); misses add 9-15 mm of spread. Below RES_Z_ON the
        # commanded gripper point is pulled toward the brick centre the script chose (its map: fitted to where
        # operators closed the gripper) by gain * weight(z).
        self.residual_gain = float(residual_gain)
        self.survey = False                  # owner 02:40: skip the turn-away survey pose between bricks (--no-survey)
        self._scanned = False                # owner 04:20: ... but look once from the survey pose at the start
        self._plate_mem: dict = {}           # colour -> the script's raw plate (hull in the top image), last seen
        self._smooth_xy: dict = {}           # brick name -> (xy, td px) shown: small changes averaged (steady views)
        self._size_votes: dict = {}          # brick name -> recent fitted sizes (the planner gets the most frequent)
        self._target_xy = None
        self._res_ik = None
        self.res_stats: list = []
        self.detector_device, self.inspect_device = detector_device, inspect_device
        # s4 as an OpenVINO IR on the iGPU, f16 (51 ms per chunk vs 143 ms PyTorch XPU; docs/bench), as ~/sort_demo
        # does; read by the script's Policy at load. Set SO101_POLICY_BACKEND=torch before starting to go back.
        for k, v in (("SO101_POLICY_BACKEND", "openvino"), ("SO101_OV_DEVICE", "GPU"), ("SO101_OV_PRECISION", "f16")):
            os.environ.setdefault(k, v)
        self.inspect_paths = (inspect_cls, inspect_patchcore)
        # "yolo": the 3-class demo (the classifier alone: circle / cross / clean; PatchCore shown, not deciding);
        # "combined": PatchCore + classifier (clean / defect / uncertain as well). Owner 05:00: PatchCore scores every
        # real view 0.54-1.0 against its clean <= 0.43, so it sent unmarked bricks to pink.
        self.decide = os.environ.get("SO101_INSPECT_DECIDE", "yolo")
        self.inspector = None                # PatchCore + mark classifier, loaded at the first IK investigate
        self._hold = threading.Event()       # set: the paused script may go on (carry to the plate Gemma chose)
        self._holding = False                # the script grasped and waits, brick in the jaws, for the drop-off
        self._paused = False                 # it is waiting right now (inside its print of "GOT THE BRICK")
        self._before = None                  # the top picture just before the grasp (to find the held brick)
        self._used_pause = False
        self._fake_plate = None              # stand-in plate for the script's empty carry after a table placement
        self.clusters: list = []             # touching bricks the script's finder skips (see _find_clusters)
        self._sep_pass: dict = {}            # cluster position key -> runs through it so far
        self._z_grip = 0.005                 # m: gripper frame height where the script closed (from its output)
        self.cams = None
        self.dir = Path(script_dir or Path.home()).expanduser()
        self.fake, self.extra, self.device = fake, list(extra), device
        self.top_still, self.hand_still = top_still, hand_still
        self.lock = threading.Lock()
        self.thread = None
        self.task = None                     # the task the script is working on (dict) or None
        self.outcome: dict = {}
        self.cond = threading.Condition()
        self.lines: list[str] = []
        self.phase = "starting"
        self.stop = False
        self.estop = False
        self._frames: dict[str, np.ndarray] = {}
        self._world = {"type": "world", "v": 1, "source": "sort demo", "bricks": [], "bins": [], "unknowns": []}
        self._td = None
        self._names: dict[str, tuple] = {}   # stable brick names: name -> (colour, xy)
        self._n = 0
        self._last_world = 0.0
        self.ids = None
        self.overlay = None
        self.arm = None
        self.view = None
        self.mode = ("sort demo on a FAKE arm (no hardware)" if fake else
                     "SORT DEMO on the real arm (Peter's sort script, ~/sort_demo)")
        if self.checkpoint != "s4":
            self.mode += f", policy {ckpt_label(self.checkpoint)}"
        self.stage_backends = {
            "world": ("sort-demo", "the script's top camera, fitted map and brick finder"),
            "render": ("sort-demo", "the script's hand camera picture (s4 sees only that)"),
            "policy": self._policy_backend(),
            "arm": ("sort-demo", "fake FK arm" if fake else "the script's driver (station_shots.Arm)"),
        }
        self._load()
        self._start()
        self._fits = None                    # the chain's own tracker on the script's top frames (display only)
        threading.Thread(target=self._fits_loop, daemon=True, name="fits").start()
        t0 = time.time()
        while self.ids is None and time.time() - t0 < 90 and self.thread.is_alive():
            time.sleep(0.2)
        if self.ids is None:
            raise SortError("the sort demo did not show the table within 90 s: " + " | ".join(self.lines[-5:]))

    # ---- the script and its hooks -----------------------------------------------------------------------------
    def _load(self):
        sys.path.insert(0, str(self.dir))
        self.g = importlib.import_module("smolvla_grasp_test")
        self.iks = importlib.import_module("ik_start")
        self.av = importlib.import_module("arm_view")
        self.ss = self.g.ss
        g, rig = self.g, self
        self._orig_find = self.iks.find_bricks
        self.iks.find_bricks = self._find_bricks
        g.print = self._print                                    # the module's own print (all its output)
        g.signal = types.SimpleNamespace(signal=lambda *a: None, SIGHUP=1)   # main() runs off the main thread

        class View:                                              # the script's web view, captured
            def __init__(self, port=0, host=""):
                pass

            def update(self, **kw):
                rig._view_update(kw)

            def note(self, **kw):
                rig._view_note(kw)

            def close(self):
                pass
        g.av.ViewServer = View
        cache = {}
        Policy = g.Policy

        def policy(path, device, cal):                           # load once, keep across main() restarts
            if path not in cache:
                cache[path] = rig._wrap_policy(Policy(path, device, cal))
            return cache[path]
        g.Policy = policy
        Arm = g.ss.Arm

        class Captured(Arm):
            def __init__(self, a):
                super().__init__(a)
                rig.arm = self
        if self.fake:
            self._install_fakes()
            FakeP = g.Policy
            g.Policy = lambda path, device, cal: rig._wrap_policy(FakeP(path, device, cal))
        else:
            g.ss.Arm = Captured
        Cams = g.Cameras

        class CapturedCams(Cams):                                # the script's cameras, for the inspection
            def __init__(self, *a, **k):
                # the overhead D415 at 1920x1080 + depth; the script still gets its 1280x720 (topcam_hires)
                from src.chain.topcam_hires import patched_pipeline
                with patched_pipeline(rig._on_hires):
                    super().__init__(*a, **k)
                rig.cams = self

            def grab(self, *a, **k):                             # every picture the script takes reaches the page
                top, hand = super().grab(*a, **k)
                rig._frames["top"], rig._frames["wrist"] = top, hand
                return top, hand
        g.Cameras = CapturedCams
        try:
            itl = importlib.import_module("ik_teacher_lib")
        except ImportError:
            sys.path.insert(0, str(self.dir / "ik_teacher"))
            itl = importlib.import_module("ik_teacher_lib")
        self.itl = itl
        self._orig_plates = itl.find_plates
        itl.find_plates = self._find_plates

    def _install_fakes(self):
        """origin/peter-dev scripts/grasp_flow_test.py, as a fake rig (no arm, no cameras)."""
        import json
        g, ss, iks, rig = self.g, self.ss, self.iks, self
        from so101_real_deploy import SafetyKinematics
        home = self.dir
        meta = json.loads((home / "so101-data/stills/top_2026-12-05/meta.json").read_text())["intrinsics"]
        K720 = np.array([[meta["fx"], 0, meta["cx"]], [0, meta["fy"], meta["cy"]], [0, 0, 1.]])
        f = 1.5 * 4 / 9
        K640 = np.array([[meta["fx"] * f, 0, (meta["cx"] * 1.5 - 240) * 4 / 9], [0, meta["fy"] * f, meta["cy"] * f], [0, 0, 1.]])
        iks.color_intrinsics = lambda pipe, w=None, h=None: K720 if w is None else K640
        top = self.top_still or str(home / "so101-data/stills/top_2026-12-05/0010_color.png")
        hand = self.hand_still or str(home / "so101-data/grasp_tests/2026-12-05/214906_t1/p00_hand.jpg")

        class FakeBus:
            def __init__(self, arm):
                self.arm, self.ser = arm, types.SimpleNamespace(close=lambda: None)

            def write_goal_positions_ticks(self, t):
                self.arm.t = np.asarray(t, float).copy()

            def read_positions_ticks(self):
                return self.arm.present()

            def disable_torque_all(self):
                pass

            def enable_torque_all(self):
                pass

            def set_torque_limit_pct(self, pct):
                pass

        class FakeArm(ss.Arm):
            def __init__(self, a):
                self.kin = SafetyKinematics(a.xml, a.calib, floor_z_m=0.005)
                self.a, self.torque, self.holding = a, False, False
                self.t = self.kin.m100_to_ticks(np.asarray(ss.REST, float))
                self.cmd = self.t.copy()
                self.bus = FakeBus(self)
                rig.arm = self

            def torque_on(self):
                self.cmd = self.present().copy()
                self.torque = True

            def present(self):
                t = self.t.copy()
                m = self.kin.ticks_to_m100(t)
                z = self.kin.fk_xyz(t)[2] * 100
                if m[5] < 17 and (z < 2.5 or self.holding):
                    self.holding = True
                    m[5] = 17.0
                elif m[5] > 25:
                    self.holding = False
                return self.kin.m100_to_ticks(m)

        class FakeCams:
            def __init__(self):
                self.top = cv2.cvtColor(cv2.imread(top), cv2.COLOR_BGR2RGB)
                self.hand = cv2.cvtColor(cv2.imread(hand), cv2.COLOR_BGR2RGB)
                self.pipe, self.hand_age_ms = None, 30

            def grab(self):
                time.sleep(0.01)
                return self.top.copy(), self.hand.copy()

            def close(self):
                pass

        class FakePolicy:
            def __init__(self, path, device, cal):
                self.sim, self.device, self.bf16, self.cal = True, "cpu", False, cal
                self.cfg, self.keys, self.hw = types.SimpleNamespace(type="fake"), [None, "hand"], {}

            def chunk(self, top_, hand_, state, prompt):
                arm = rig.arm
                ik = iks.IK(arm.kin)
                st = np.asarray(state, float)
                t0 = arm.kin.m100_to_ticks(st)
                pos, R = ik.pose(t0)
                acts = []
                for k in range(50):
                    if "grasp" in prompt:
                        z = max(0.005, pos[2] - 0.002 * (k + 1))
                        q, _ = ik.solve(np.r_[pos[:2], z], R[:, 2], t0, iterations=40)
                        m = arm.kin.ticks_to_m100(q)
                        m[5] = 32.0 if z > 0.008 else 5.0
                    else:
                        m = st.copy()
                        m[5] = 40.0
                    acts.append(m)
                return np.array(acts, np.float32)
        g.ss.Arm, g.Cameras, g.Policy = FakeArm, FakeCams, FakePolicy
        real_path = g.checkpoint_path

        def fake_path(n):                    # the chosen checkpoint when it exists here, else s4 (the fake policy is scripted)
            try:
                return real_path(n)
            except SystemExit:
                return str(home / "so101-models/peter_smolvla_sim_grasp_release_v4")
        g.checkpoint_path = fake_path

    def _argv(self):
        a = ["grasp", "-c", self.checkpoint, "--go", "--sort", "--trials", "100000", "--view-port", "8790", "--device", self.device]
        if not self.survey:
            a.append("--no-survey")          # wait at the loading pose instead of turning away between bricks
        if self.fake:
            a += ["--hz", "120", "--log", str(self.dir / "flowtest/chain.csv")]
            (self.dir / "flowtest").mkdir(exist_ok=True)
        return a + self.extra

    def _start(self):
        def run():
            sys.argv = self._argv()
            self.phase = "starting the sort demo"
            try:
                self.g.main()
            except SystemExit as exc:
                self._print(f"[sort demo exited: {exc}]")
            except BaseException as exc:                      # never take the chain down
                log.exception("sort demo")
                self._print(f"[sort demo failed: {type(exc).__name__}: {exc}]")
            finally:
                self.phase = "stopped (arm parked)"
                with self.cond:
                    self.outcome.setdefault("ended", True)
                    self.cond.notify_all()
        self.stop = False
        self._stop_sent = False
        self.thread = threading.Thread(target=run, daemon=True, name="sort-demo")
        self.thread.start()

    # ---- grasp residual: nudge s4's descent toward the brick centre ---------------------------------------------
    RES_Z_ON, RES_Z_FULL, RES_MAX = 0.06, 0.03, 0.02          # m: start, full strength, largest shift per action

    def _wrap_policy(self, pol):
        orig = pol.chunk

        def chunk(top, hand, state, prompt):
            acts = orig(top, hand, state, prompt)
            if "grasp" in str(prompt) and self.residual_gain > 0 and self._target_xy is not None and self.arm is not None:
                try:
                    acts = self._residual(np.array(acts, float))
                except Exception:
                    log.exception("grasp residual")
            return acts
        pol.chunk = chunk
        return pol

    def _residual(self, acts):
        """One damped least-squares step per action on the script's own arm model: the gripper frame's xy moves by
        gain * w(z) * (brick centre - xy), at most RES_MAX; w = 0 above RES_Z_ON, 1 below RES_Z_FULL. Height, tool
        direction (to first order) and the gripper command stay as s4 asked."""
        import mujoco as mj
        kin = self.arm.kin
        if self._res_ik is None:
            self._res_ik = self.iks.IK(kin)
        ik = self._res_ik
        idx = ik.vidx[:5]
        jp, jr = np.zeros((3, ik.m.nv)), np.zeros((3, ik.m.nv))
        tgt = np.asarray(self._target_xy, float)
        shifts = []
        for i, a in enumerate(acts):
            t = kin.m100_to_ticks(a)
            p, _ = ik.pose(t)
            w = float(np.clip((self.RES_Z_ON - p[2]) / (self.RES_Z_ON - self.RES_Z_FULL), 0.0, 1.0))
            if w <= 0:
                continue
            dp = self.residual_gain * w * (tgt - p[:2])
            n = float(np.linalg.norm(dp))
            if n > self.RES_MAX:
                dp *= self.RES_MAX / n
            if n < 5e-4:
                continue
            mj.mj_jacSite(ik.m, ik.d, jp, jr, ik.site)
            J = jp[:2, idx]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(2), dp)
            t2 = np.asarray(t, float).copy()
            t2[:5] += dq * 4096.0 / (2 * np.pi)
            m2 = np.asarray(kin.ticks_to_m100(t2), float)
            m2[5] = a[5]
            acts[i] = m2
            shifts.append(1000 * float(np.linalg.norm(dp)))
        if shifts:
            self.res_stats.append({"t": round(time.time(), 1), "n": len(shifts), "mean_mm": round(float(np.mean(shifts)), 1),
                                   "max_mm": round(float(np.max(shifts)), 1)})
            del self.res_stats[:-50]
            self._print(f"[chain] grasp residual: {len(shifts)} actions nudged toward the brick centre, mean "
                        f"{np.mean(shifts):.1f} mm, max {np.max(shifts):.1f} mm")
        return acts

    def _waiting_for_brick(self) -> bool:
        """The script sits in its brick search (not grasping, carrying or paused)."""
        return bool(self.lines) and "waiting for one brick" in self.lines[-1] and not self._paused

    def _check_stop(self):
        """STOP = one KeyboardInterrupt in the script's thread (its own Ctrl+C path: summary, then park). Only ONCE
        per stop: raising again from its cleanup prints (2026-12-06 01:47) killed summary() and the arm was left
        standing at the survey pose with torque on instead of parking."""
        if self.stop and not self._stop_sent:
            self._stop_sent = True
            raise KeyboardInterrupt

    # hooks -----------------------------------------------------------------------------------------------------
    def _print(self, *args, **kw):
        text = " ".join(str(a) for a in args)
        builtins.print(text, flush=True)
        for line in text.splitlines():
            line = line.rstrip()
            if not line.strip():
                continue
            self.lines.append(line)
            del self.lines[:-400]
            self._outcome(line)
            if "GOT THE BRICK" in line:
                if self._holding:
                    self._pause()                     # inspection first; plates are looked at again after it
                self._refresh_plates("after the grasp" if not self._used_pause else "after the inspection")
                self._used_pause = False
        self._check_stop()

    def _pause(self):
        """The script holds the brick lifted over where it lay and waits here (in its own thread) until the chain
        has inspected it and Gemma chose the drop-off (place) or the run stops."""
        self._paused = True
        self._used_pause = True
        self.phase = "holding the brick: waiting for the inspection and the drop-off"
        try:
            while not self._hold.wait(0.2):
                self._check_stop()
        finally:
            self._paused = False

    def _outcome(self, line):
        o = None
        mz = re.search(r"(?:gripping at|closes at|began closing at) (-?\d+(?:\.\d+)?) cm", line)
        if mz:
            self._z_grip = float(mz.group(1)) / 100
        if "GOT THE BRICK" in line:
            o = {"grasp": True, "grasp_detail": line.strip()}
        elif re.search(r"cm up: missed", line):
            o = {"grasp": False, "grasp_detail": line.strip()}
            self._seen_t = time.time()                        # the lost-brick clock starts at the miss, not at the last
                                                              # sighting before the grasp (04:47: gave up 1 s after it)
        elif "released into the" in line:
            o = {"place": True, "place_detail": line.strip()}
        elif "putting the brick back" in line:
            o = {"place": False, "place_detail": line.strip()}
        elif "every brick left had" in line:
            o = {"exhausted": True, "detail": line.strip()}
        elif "out of the arm's reach" in line:
            o = {"unreachable": True, "detail": line.strip()}
        if o is not None:
            with self.cond:
                self.outcome.update(o)
                if "place" in o:                              # done with this brick: show the script nothing more
                    self.task = None
                self.cond.notify_all()

    def _view_update(self, kw):
        if kw.get("top") is not None:
            self._frames["top"] = kw["top"]
        if kw.get("hand") is not None:
            self._frames["wrist"] = kw["hand"]
            self._frames["p_hand"] = kw["hand"]
        if kw.get("lines"):
            self.phase = str(kw["lines"][-1])
        self._step()

    def _view_note(self, kw):
        if kw.get("phase"):
            self.phase = str(kw["phase"])
        self._step()

    def _step(self):
        self._check_stop()                                    # the chain's hooks run in the chain thread (_wait)

    def _find_bricks(self, rgb, view, brick_height=None):
        res = self._orig_find(rgb, view, brick_height) if brick_height is not None else self._orig_find(rgb, view)
        bricks, td, mask = res
        if view is getattr(self, "view", None) or self.view is None:
            self.view = view
            self._frames["top"] = rgb
            self._td = td
            if time.time() - self._last_world > STILL_WORLD_S or self.task is None:
                try:
                    self.clusters = self._find_clusters(bricks, td, mask, view)
                except Exception:
                    log.exception("clusters")
                self._update_world(bricks, rgb, view)
        self._check_stop()
        if not self._scanned and not self.fake and self.arm is not None and self.cams is not None:
            self._scanned = True
            try:
                self._scan_once()
            except Exception:
                log.exception("start scan")
        t = self.task
        if t is None:
            return [], td, mask
        self._before = rgb                                    # the last look before the grasp
        want = np.asarray(t["brick_xyz"][:2], float)
        if t.get("in_plate"):                                 # only for a brick named in a plate (not after a miss)
            try:                                              # a brick in a plate: the tracker sees it, the script not
                bricks = list(bricks) + [b for b in self._tracker_plate_bricks(view, bricks) if b["colour"] == t["colour"]]
            except Exception:
                log.exception("bricks in plates")
        cand = [b for b in bricks if b["colour"] == t["colour"]]   # never another colour (04:28: after a miss of the
                                                                    # yellow B6 it took the green 2x4 4.7 cm away)
        near = [b for b in cand if np.hypot(*(np.asarray(b["xy"]) - want)) < 0.06]
        # a miss can push the brick: then the nearest one of its colour up to 12 cm away is still the task's brick
        cand = near or [b for b in cand if b["colour"] == t["colour"] and np.hypot(*(np.asarray(b["xy"]) - want)) < 0.12]
        chosen = sorted(cand, key=lambda b: np.hypot(*(np.asarray(b["xy"]) - want)))[:1]
        if chosen:
            self._target_xy = np.asarray(chosen[0]["xy"], float)   # the grasp residual pulls toward this
            self._seen_t = time.time()
        return chosen, td, mask

    def _scan_once(self):
        """Once at the start, from the script's own thread while it waits for a task: up to the survey pose (turned
        away, the whole table in view), remember every plate, back to where it waits. With --no-survey the arm
        waits in front of a plate (the green one) and the plate finder misses it; the memory keeps it."""
        g, ss, arm = self.g, self.g.ss, self.arm
        home = arm.cmd.copy()

        def pose(body):                                       # the gripper stays as it is
            t = np.array(arm.ticks(body, ss.GRIP_OPEN), float)
            t[5] = home[5]
            return t
        self._print("[chain] one look from the survey pose: every plate in view")
        arm.move(pose(ss.LOAD), 2.0)
        arm.move(pose(g.SURVEY), 1.8)
        time.sleep(0.6)
        for _ in range(3):
            rgb = self.cams.grab()[0]
            for pl in self._orig_plates(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[0]:
                self._plate_mem[pl["colour"]] = pl
        self._frames["top"] = rgb
        arm.move(pose(ss.LOAD), 1.8)
        arm.move(home, 1.5)
        self._load_plate_mem()                                # colours not seen now: from the last session
        self._save_plate_mem()
        self._print(f"[chain] plates seen: {', '.join(sorted(self._plate_mem)) or 'none'}")

    def _load_plate_mem(self):
        """Plates of the last session (a plate full of bricks is not found again: its outline breaks up)."""
        try:
            import json as _json
            for c, hull in _json.loads(self.PLATE_MEM_FILE.read_text()).items():
                h = np.asarray(hull, np.int32).reshape(-1, 1, 2)
                self._plate_mem.setdefault(c, {"colour": c, "hull": h, "area": int(cv2.contourArea(h)),
                                               "centre": tuple(map(float, h.reshape(-1, 2).mean(0)))})
        except Exception:
            pass

    def _save_plate_mem(self):
        try:
            import json as _json
            self.PLATE_MEM_FILE.parent.mkdir(parents=True, exist_ok=True)
            self.PLATE_MEM_FILE.write_text(_json.dumps({c: np.asarray(p["hull"]).reshape(-1, 2).tolist()
                                                        for c, p in self._plate_mem.items()}))
        except Exception:
            log.exception("plate memory")

    def _with_memory(self, plates: list) -> list:
        """Plates seen now, plus remembered ones of the colours not seen now (the arm can hide a plate, bricks in a
        plate break its outline). A plate is remembered only when it looks whole (area near a KALAS plate's)."""
        for pl in plates:
            area = float(cv2.contourArea(np.asarray(pl["hull"], np.float32).reshape(-1, 1, 2)))
            old = self._plate_mem.get(pl["colour"])
            old_area = float(cv2.contourArea(np.asarray(old["hull"], np.float32).reshape(-1, 1, 2))) if old else 0.0
            if old is None or area >= 0.8 * old_area:
                self._plate_mem[pl["colour"]] = pl
        seen = {pl["colour"] for pl in plates}
        return list(plates) + [pl for c, pl in self._plate_mem.items() if c not in seen]

    TRACKER_COLOUR = {"cyan": "blue"}         # the script's hue names (it calls the cyan bricks blue)
    BRICK_TOP_ON_PLATE = 0.0192 + 0.008       # m: top face of a brick standing on a KALAS plate's floor

    def _tracker_plate_bricks(self, view, bricks, table: bool = True) -> list:
        """Bricks in the plates, which the script's finder can't see (the brick's blob merges with the plate's), from
        the chain's tracker (YOLO masks, 3D top-face fits), as script brick dicts in its map: shown with a name and
        graspable by ID (owner 04:50). Bricks the script already has (same pixel) are left out."""
        H_td = getattr(view, "H_td", None)
        boxes = getattr(getattr(self, "_fits", None), "last_boxes", None) or []
        if H_td is None or not boxes:
            return []
        plates = []
        for pl in self._plate_mem.values():
            pts = pl["hull"].reshape(-1, 2).astype(np.float64)
            poly = view.map.xy(pts) if hasattr(view, "map") else np.array(
                [view.to_xy(u, v) for u, v in cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H_td).reshape(-1, 2)])
            c = poly.mean(0)
            plates.append((c, float(np.median(np.linalg.norm(poly - c, axis=1)))))
        taken = [np.asarray(b["px"], float) for b in bricks if b.get("px") is not None]
        out = []
        for bx in boxes:
            td = cv2.perspectiveTransform(np.asarray(bx["corners_uv"], float).reshape(-1, 1, 2), H_td).reshape(-1, 2)
            ctr = td.mean(0)
            if any(np.hypot(*(ctr - t)) < 25 for t in taken):
                continue
            seen = np.asarray(view.to_xy(*ctr), float)
            top_z = bx.get("top_z")                           # measured by depth (None without)
            xy = view.lift(seen, top_z or self.BRICK_TOP_ON_PLATE)
            in_plate = any(np.hypot(*(xy - c)) < r - 0.01 for c, r in plates)
            if top_z is not None:
                in_plate = in_plate and top_z > 0.023           # in a plate's circle AND standing on its floor
            if not in_plate:
                if not table:
                    continue
                # on the table but not in the script's list: touching others (its finder skips merged blobs) or
                # under the parked arm. Named all the same, and graspable by ID (owner 05:15 "where are their names")
                xy = view.lift(seen, top_z or 0.0192)
            e1, e2 = td[1] - td[0], td[2] - td[1]
            e = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
            L, W = 1000 * bx["L"], 1000 * bx["W"]
            shape = "1x2" if W < 0.75 * 31.8 else ("2x4" if L > 1.5 * 31.8 else "2x2")
            out.append(dict(xy=xy, seen_xy=seen, yaw=float(np.arctan2(e[1], -e[0])), size_mm=(int(L), int(W)),
                            area_mm2=int(L * W), colour=self.TRACKER_COLOUR.get(bx["colour"], bx["colour"]), shape=shape,
                            px=(float(ctr[0]), float(ctr[1])), box=td.astype(np.float32), in_plate=in_plate,
                            tracker=True))
        return out

    def _plates_in(self, top_rgb):
        """The script's plates_in() (same finder, same map): [{colour, xy, poly}] in its fitted map."""
        out = []
        view = self.view
        for pl in self._with_memory(self._orig_plates(cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR))[0]):
            pts = pl["hull"].reshape(-1, 2).astype(np.float64)
            if hasattr(view, "map"):
                poly = view.map.xy(pts)
            else:
                q = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), view.H_td).reshape(-1, 2)
                poly = np.array([view.to_xy(u, v) for u, v in q])
            out.append(dict(colour=pl["colour"], xy=poly.mean(0), poly=poly.astype(np.float32)))
        return out

    def _refresh_plates(self, why: str):
        """Bowls and plates may have moved since the script looked (before the grasp, or before a 30 s inspection):
        look again and update, in place, the plate list main() hands to carry_and_release, so its IK carry goes to
        where the plate is now. A plate not seen now (the arm can hide one) keeps its last position."""
        import inspect as _inspect
        if self.view is None or self.cams is None:
            return
        f = _inspect.currentframe()
        while f is not None and not (f.f_code.co_name == "main" and isinstance(f.f_locals.get("plates"), list)):
            f = f.f_back
        if f is None:
            return
        plates = f.f_locals["plates"]
        del f
        try:
            fresh = self._plates_in(self.cams.grab()[0])
        except Exception:
            log.exception("plate refresh")
            return
        want = (self.task or {}).get("plate")
        if self._fake_plate is not None:                      # after a table placement: only the stand-in
            plates[:] = [self._fake_plate]
            self._print("[chain] brick placed on the table by the chain: empty carry to finish the trial")
            return
        if want and want != "*":
            fresh = [p for p in fresh if p["colour"] == want]
        moved = []
        merged = {p["colour"]: p for p in plates}
        for p in fresh:
            old = merged.get(p["colour"])
            d = None if old is None else 1000 * float(np.linalg.norm(np.asarray(old["xy"]) - p["xy"]))
            if d is None or d > 10:
                what = "new" if d is None else f"moved {d:.0f} mm"
                moved.append(f"{p['colour']} {what} -> [{100 * p['xy'][0]:.1f}, {100 * p['xy'][1]:.1f}] cm")
            merged[p["colour"]] = p
        plates[:] = list(merged.values())
        self._print(f"[chain] plates looked at again {why}: " + ("; ".join(moved) if moved else "none moved"))

    def _find_plates(self, bgr, *a, **k):
        res = self._orig_plates(bgr, *a, **k)
        plates, rest = self._with_memory(list(res[0])), tuple(res[1:])
        self._plates_raw = plates
        t = self.task
        if t is not None and t.get("plate") != "*":           # "*": the plate follows after the inspection
            want = t.get("plate")
            plates = [p for p in plates if want and p["colour"] == want]
        return (plates, *rest)

    # ---- world for the planner and the page -------------------------------------------------------------------
    def _name(self, colour, xy):
        best = min(((n, np.hypot(*(np.asarray(v[1]) - xy))) for n, v in self._names.items() if v[0] == colour),
                   key=lambda x: x[1], default=(None, 1.0))
        if best[0] is not None and best[1] < 0.03:
            self._names[best[0]] = (colour, xy)
            return best[0]
        self._n += 1
        name = f"brick_{self._n}"
        self._names[name] = (colour, xy)
        return name

    def _update_world(self, bricks, rgb, view):
        self._last_world = time.time()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        try:
            plates_raw = self._with_memory(self._orig_plates(bgr)[0])
        except Exception:
            plates_raw = []
        bins = []
        for pl in plates_raw:
            pts = pl["hull"].reshape(-1, 2).astype(np.float64)
            poly = view.map.xy(pts) if hasattr(view, "map") else np.array(
                [view.to_xy(u, v) for u, v in cv2.perspectiveTransform(pts.reshape(-1, 1, 2), view.H_td).reshape(-1, 2)])
            c = poly.mean(0)
            r = float(np.median(np.linalg.norm(poly - c, axis=1)))
            bins.append({"id": len(bins) + 1, "name": f"plate_{pl['colour']}", "kind": "plate", "color_name": pl["colour"],
                         "pos": [round(float(c[0]), 4), round(float(c[1]), 4), 0.0], "radius": round(r, 3), "role": ""})
        out = []
        try:
            in_plates = self._tracker_plate_bricks(view, bricks)
        except Exception:
            log.exception("bricks in plates")
            in_plates = []
        sizes = self._fit_sizes(bricks, view) + [b["shape"] for b in in_plates]
        for b, size in zip(list(bricks) + in_plates, sizes):
            xy = np.asarray(b["xy"], float)
            name = self._name(b["colour"], xy)
            prev = self._smooth_xy.get(name)                  # small changes are noise: average them (steady views)
            if prev is not None and np.hypot(*(xy - prev[0])) < 0.008:
                xy = prev[0] + 0.3 * (xy - prev[0])
                if b.get("px") is not None and prev[1] is not None:
                    b = {**b, "px": tuple(np.asarray(prev[1]) + 0.3 * (np.asarray(b["px"]) - np.asarray(prev[1])))}
            self._smooth_xy[name] = (xy, b.get("px"))
            if size:                          # a vote over the last fits: one frame with the arm passing can't flip it
                votes = self._size_votes.setdefault(name, deque(maxlen=7))
                votes.append(size)
            votes = self._size_votes.get(name)
            if votes:
                size = max(set(votes), key=list(votes).count)
            cz, sz = np.cos(b["yaw"] / 2), np.sin(b["yaw"] / 2)
            out.append({"id": int(name.split("_")[1]), "name": name, "kind": f"brick_{size or b['shape']}", "color_name": b["colour"],
                        "pos": [round(float(xy[0]), 4), round(float(xy[1]), 4), 0.0096], "quat": [round(cz, 4), 0, 0, round(sz, 4)],
                        "held": False, "yaw_rad": round(float(b["yaw"]), 3), "px": b.get("px"),
                        "in_plate": bool(b.get("in_plate")), "tracker": bool(b.get("tracker"))})
        out.sort(key=lambda b: b["id"])
        self._world = {"type": "world", "v": 1, "source": "sort demo (script's fitted map)", "t": round(time.time(), 2),
                       "unit": "m", "bricks": out, "bins": bins, "unknowns": [], "table_z": 0.0,
                       "clusters": [{k: v for k, v in c.items() if k != "contour_td"} for c in self.clusters],
                       "ext": {"phase": self.phase}}
        from src.chain.perception import scene_from_world
        fresh = scene_from_world(self._world)
        if self.ids is None:
            self.ids = fresh
        else:                                       # keep IDs: bricks by stable name, plates by colour
            old_b = {b.source_id: b.id for b in self.ids.bricks}
            old_g = {g.source_id: g.id for g in self.ids.goals}
            nb = max([int(x[1:]) for x in old_b.values()] + [0])
            for b in fresh.bricks:
                if b.source_id in old_b:
                    b.id = old_b[b.source_id]
                else:
                    nb += 1
                    b.id = f"B{nb}"
            gid = {g.id: old_g.get(g.source_id, g.id) for g in fresh.goals}
            for g in fresh.goals:
                g.id = gid[g.id]
            for b in fresh.bricks:
                if b.in_goal:
                    b.in_goal = gid.get(b.in_goal, b.in_goal)
            gone = [b for b in self.ids.bricks if b.source_id not in {x.source_id for x in fresh.bricks}]
            for b in gone:
                b.visible = False
            fresh.bricks += gone
            self.ids = fresh
        try:
            self.overlay = self._draw(view)
        except Exception:                                     # a drawing bug must never stop the worker
            log.exception("planner picture")

    def _fit_sizes(self, bricks, view) -> list:
        """Sizes for the planner from the chain's tracker (3D top-face fits, frame 'fits'), matched to the script's
        bricks by raw camera pixel; the script measures its blobs in its table view, where the side faces stretch
        them (a 2x2 came out as 2x4). None where no fit matches (e.g. yellow: not a class of the detector)."""
        fits = getattr(self._fits, "last_fits", None) or []
        out = []
        H_td = getattr(view, "H_td", None)
        for b in bricks:
            kind = None
            if fits and H_td is not None and b.get("px") is not None:
                uv = cv2.perspectiveTransform(np.array([[b["px"]]], float), np.linalg.inv(H_td)).reshape(2)
                d, f = min(((float(np.hypot(*(np.asarray(f[0]) - uv))), f) for f in fits), key=lambda x: x[0])
                if d < 35:
                    L, W = f[2], f[3]
                    kind = "1x2" if W < 0.024 else "2x2" if L < 0.042 else "2x3" if L < 0.055 else "2x4"
            out.append(kind)
        return out

    # ---- touching bricks: tracked as a blob, separated by running through them ------------------------------
    SINGLE_MAX_MM2 = 4200                    # the script's finder: a single brick is 250..4200 mm2, nearly rectangular
    CLUSTER_MIN_MM2 = 700
    CLUSTER_MAX_MM2 = 12000                  # more than ~4 touching bricks is a full plate or a pile, never run through
    PLATE_MEM_FILE = Path.home() / ".cache/so101-chain/plates.json"

    def _find_clusters(self, bricks, td, mask, view) -> list:
        """Blobs in the script's own brick mask (its table view, same frame) that its finder rejected as a single
        brick: too large or not rectangular, i.e. bricks touching. Each: centre and long axis in the script's map,
        size, area, an estimated count, colours, and the members our tracker (YOLO masks, frame 'fits') separates
        inside it. Blobs on a plate (sorted bricks) are left out."""
        px_mm = view.s * 1000.0
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        taken = [np.asarray(b["px"], float) for b in bricks if b.get("px") is not None]
        plates = [(np.asarray(view.to_px(np.asarray(p["pos"][:2]))), p["radius"] / view.s)
                  for p in self._world.get("bins", [])]
        hsv = cv2.cvtColor(td, cv2.COLOR_RGB2HSV)
        fits = getattr(self._fits, "last_fits", None) or []
        H_td = getattr(view, "H_td", None)
        out = []
        for c in cs:
            area = cv2.contourArea(c) * px_mm ** 2
            if area < self.CLUSTER_MIN_MM2 or area > self.CLUSTER_MAX_MM2:
                continue                                       # (05:05: a pink plate full of bricks became 'C1 ~12')
            (cu, cv_), (w, h), ang = cv2.minAreaRect(c)
            centre = np.array([cu, cv_])
            if any(cv2.pointPolygonTest(c, (float(t[0]), float(t[1])), False) >= 0 for t in taken) and area <= self.SINGLE_MAX_MM2:
                continue                                       # a brick the script already has
            if area <= self.SINGLE_MAX_MM2 and cv2.contourArea(c) / max(w * h, 1) >= 0.65 and max(w, h) * px_mm <= 95:
                continue                                       # single-brick sized and rectangular
            if any(np.linalg.norm(centre - pc) < max(r - 0.01 / view.s, 0) for pc, r in plates):
                continue                                       # lies on a plate
            pts = c.reshape(-1, 2).astype(float)
            if any(np.mean(np.linalg.norm(pts - pc, axis=1) < r + 0.01 / view.s) > 0.5 for pc, r in plates):
                continue                                       # mostly inside a plate's circle: a piece of the plate
                                                               # the arm cuts (04:25: green plate shown as C1)
            box = cv2.boxPoints(((cu, cv_), (w, h), ang))
            e1, e2 = box[1] - box[0], box[2] - box[1]
            e = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
            yaw = float(np.arctan2(e[1], -e[0]))                # long axis on the table (u = -x, v = +y), as find_bricks
            inside = np.zeros(mask.shape, np.uint8)
            cv2.drawContours(inside, [c], -1, 1, -1)
            hues = hsv[..., 0][inside > 0]
            colours = []
            for lo, hi, name in getattr(self.iks, "HUES", []):
                frac = float(np.mean((hues >= lo) & (hues < hi))) if hues.size else 0.0
                if frac > 0.15 and name not in colours:
                    colours.append(name)
            members = []
            if fits and H_td is not None:
                for uv, colour, L, W in fits:
                    q = cv2.perspectiveTransform(np.array([[uv]], float), H_td).reshape(2)
                    if cv2.pointPolygonTest(c, (float(q[0]), float(q[1])), True) >= -3:
                        kind = "1x2" if W < 0.024 else "2x2" if L < 0.042 else "2x3" if L < 0.055 else "2x4"
                        members.append({"colour": colour, "kind": kind, "xy": [round(float(v), 4) for v in view.to_xy(*q)]})
            xy = view.to_xy(cu, cv_)
            out.append({"id": len(out) + 1, "name": f"cluster_{len(out) + 1}", "kind": "cluster",
                        "pos": [round(float(xy[0]), 4), round(float(xy[1]), 4), 0.0], "yaw_rad": round(yaw, 3),
                        "size_mm": [round(max(w, h) * px_mm), round(min(w, h) * px_mm)], "area_mm2": round(area),
                        "n_est": int(max(len(members), round(area / 1150.0), 2)), "colours": colours,
                        "members": members, "contour_td": c.reshape(-1, 2).tolist()})
        return out

    Z_RUN = 0.012                            # m: gripper frame height of the run (bricks are 19 mm, studs 24)

    def separate(self, which=None) -> dict:
        """Run the closed gripper straight through each cluster's middle at Z_RUN (the script waits for a task and
        does not move the arm meanwhile): the first run across the cluster's long axis, the next one along it. The
        script's own IK and driver (step clamp, floor guard); the arm goes back to where it waited."""
        if self.task is not None or self._paused:
            return {"ok": False, "detail": "the sort demo is busy with a brick"}
        if self.arm is None or self.view is None:
            return {"ok": False, "detail": "the sort demo has not started its arm yet"}
        todo = [c for c in self.clusters if which is None or c["id"] == which]
        if not todo:
            return {"ok": False, "detail": "no cluster of touching bricks is seen"}
        arm, ss = self.arm, self.ss
        solver = self.iks.IK(arm.kin)
        home = arm.cmd.copy()
        shut = arm.ticks(ss.LOAD, ss.GRIP_CLOSED)[5]
        done = []
        try:
            for c in todo:
                key = (round(c["pos"][0], 2), round(c["pos"][1], 2))
                n = self._sep_pass.get(key, 0)
                ang = c["yaw_rad"] + (np.pi / 2 if n % 2 == 0 else 0.0)     # across first, then along
                d = np.array([np.cos(ang), np.sin(ang)])
                half = (c["size_mm"][0] if n % 2 else c["size_mm"][1]) / 2000.0 + 0.04
                ctr = np.asarray(c["pos"][:2], float)
                pts = [ctr + d * s_ for s_ in np.linspace(-half, half, 6)]
                self.phase = f"running through cluster C{c['id']} ({'across' if n % 2 == 0 else 'along'})"
                q, info = solver.solve(np.r_[pts[0], 0.08], None, arm.cmd, vertical=0.02)
                if info["err_mm"] > 12:
                    done.append(f"C{c['id']}: start out of reach")
                    continue
                q[5] = shut
                arm.move(q, 1.2)
                seq = [np.r_[pts[0], self.Z_RUN]] + [np.r_[p_, self.Z_RUN] for p_ in pts[1:]] + [np.r_[pts[-1], 0.08]]
                for k, target in enumerate(seq):
                    q, info = solver.solve(target, None, q, vertical=0.02)
                    if info["err_mm"] > 12:
                        break
                    q[5] = shut
                    arm.move(q, 0.8 if k == 0 else 0.35)
                self._sep_pass[key] = n + 1
                done.append(f"C{c['id']} (~{max(len(c.get('members', [])), c['n_est'])} bricks): ran {'across' if n % 2 == 0 else 'along'}")
        finally:
            arm.move(home, 1.5)                                # back where the script waits
        return {"ok": True, "detail": "; ".join(done)}

    def _needs_topdown(self) -> bool:
        """Does the worker's checkpoint see the top camera (then Gemma gets the same straight-down view)? s4 and GRAB+
        see only the hand camera: Gemma then gets the overhead camera as it is, not forced into a top-down warp
        (owner 04:40)."""
        ck = getattr(self, "_td_ck", None)
        if ck is None or ck[0] != self.checkpoint:
            top = False
            try:
                import json as _json
                cfg = _json.loads((Path(self.g.checkpoint_path(self.checkpoint)) / "config.json").read_text())
                top = any(k.endswith(("camera1", ".top")) for k in cfg.get("input_features", {}))
            except BaseException:
                pass
            self._td_ck = ck = (self.checkpoint, top)
        return ck[1]

    def _draw(self, view, highlight=None):
        """Gemma's picture with the chain's IDs: the raw overhead camera for a hand-only worker, the script's
        straight-down warp for one that sees the top camera."""
        if self._td is None:
            return None
        H_td = getattr(view, "H_td", None)
        raw = self._frames.get("top")
        if raw is not None and H_td is not None and not self._needs_topdown():
            img, Hi = raw.copy(), np.linalg.inv(H_td)
            to_img = lambda pts: cv2.perspectiveTransform(np.asarray(pts, float).reshape(-1, 1, 2), Hi).reshape(-1, 2)  # noqa: E731
            scale = 1.6
        else:
            img, to_img, scale = self._td.copy(), (lambda pts: np.asarray(pts, float).reshape(-1, 2)), 1.0
        fs = lambda f: f * scale                              # noqa: E731
        hl = highlight or {}
        by_src = {b.source_id: b for b in (self.ids.bricks if self.ids else [])}
        for b in self._world["bricks"]:
            idb = by_src.get(b["name"])
            if idb is None or not idb.visible:
                continue
            u, v = to_img([b["px"] if b.get("px") else view.to_px(b["pos"][:2])])[0]
            col = hl.get(idb.id, (255, 255, 255))
            cv2.circle(img, (int(u), int(v)), int(fs(4)), col, -1)
            cv2.putText(img, idb.id, (int(u + fs(6)), int(v - fs(6))), cv2.FONT_HERSHEY_SIMPLEX, fs(0.6), (0, 0, 0), int(fs(3)))
            cv2.putText(img, idb.id, (int(u + fs(6)), int(v - fs(6))), cv2.FONT_HERSHEY_SIMPLEX, fs(0.6), col, max(1, int(fs(1))))
        for c in self.clusters:
            pts = c.get("contour_td", [])
            if len(pts):
                q = to_img(pts).astype(np.int32)
                cv2.polylines(img, [q.reshape(-1, 1, 2)], True, (255, 160, 0), int(fs(2)))
                u, v = q.min(0)
                label = f"C{c['id']} ~{max(len(c.get('members', [])), c['n_est'])} touching"
                cv2.putText(img, label, (int(u), int(v - fs(6))), cv2.FONT_HERSHEY_SIMPLEX, fs(0.55), (0, 0, 0), int(fs(3)))
                cv2.putText(img, label, (int(u), int(v - fs(6))), cv2.FONT_HERSHEY_SIMPLEX, fs(0.55), (255, 160, 0), max(1, int(fs(1))))
        for g in (self.ids.goals if self.ids else []):
            u, v = to_img([view.to_px(g.xyz[:2])])[0]
            col = hl.get(g.id, (255, 255, 0))
            cv2.putText(img, g.id, (int(u - fs(12)), int(v + fs(6))), cv2.FONT_HERSHEY_SIMPLEX, fs(0.8), (0, 0, 0), int(fs(4)))
            cv2.putText(img, g.id, (int(u - fs(12)), int(v + fs(6))), cv2.FONT_HERSHEY_SIMPLEX, fs(0.8), col, int(fs(2)))
        return img

    # ---- try in sim, run in real: what the twin starts from ----------------------------------------------------
    def gate_state(self):
        """(world, joints) for the chain's twin rehearsal (src/chain/fusion.py). The world is in the script's fitted
        map, whose frame is the s4 convention (tick 2047 = the simulator's zero), so the twin needs no conversion.
        The twin's arm starts at the simulator's home: between tasks the script parks at its survey pose (turned far
        to the side, outside the sim teacher's workspace guard), and every task goes through its loading pose to the
        start above the brick, as Peter's sim demonstrations go from home (Sorter.demo_start)."""
        return self.world(), np.array([0.60, -0.75, 0.95, 0.45, 0.0, 0.45])

    def gate_checkpoint(self) -> str | None:
        """The checkpoint the script itself loads: the twin rehearses with the same model."""
        try:
            return str(self.g.checkpoint_path(self.checkpoint))
        except BaseException:
            return None

    def _on_hires(self, full_rgb, depth):
        """From the camera thread of the script, about twice a second: the overhead frame at full resolution and the
        depth aligned to it (metres)."""
        self._top_hi, self._depth, self._hi_t = full_rgb, depth, time.time()

    def _planner_name(self, uv, colour):
        """The planner's ID (B#) of the script's brick at this raw top pixel (same colour preferred), or None: the
        tracker's 3D fits are labelled with the names Gemma and the overlay use."""
        ids = self.ids
        if ids is None:
            return None
        cand = [b for b in self._world.get("bricks", []) if b.get("px") is not None]
        if not cand:
            return None
        H_td = getattr(self.view, "H_td", None)                  # px is in the script's top-down picture

        def raw(b):
            q = np.array([[b["px"][:2]]], float)
            return cv2.perspectiveTransform(q, np.linalg.inv(H_td)).reshape(2) if H_td is not None else q.reshape(2)
        d = lambda b: float(np.hypot(*(raw(b) - np.asarray(uv, float)[:2])))  # noqa: E731
        same = [b for b in cand if b["color_name"] == colour] or cand
        b = min(same, key=d)
        if d(b) > 45:
            return None
        return next((x.id for x in ids.bricks if x.source_id == b["name"]), None)

    def _fits_loop(self):
        """About once a second: the chain's tracker (drift-corrected, 3D box fits, plate rims, textures) on the
        script's latest top frame, as frame 'fits' and the texture sheet (GET /api/frame/textures). Display only:
        the script steers the arm with its own map."""
        try:
            from src.chain.perception import BrickDetector, FitsView, TopGeometry
            from src.chain.rig_real import PREP_DIR
            self._fits = FitsView(TopGeometry.from_prep(PREP_DIR / "calib.json").load_3d(), BrickDetector(device=self.detector_device))
            self._fits.namer = self._planner_name
        except Exception:
            log.exception("fits view")
            return
        n = 0
        while True:
            top = self._frames.get("top")
            if top is not None:
                try:
                    fresh = time.time() - getattr(self, "_hi_t", 0.0) < 3.0
                    hi = getattr(self, "_top_hi", None) if fresh else None
                    dep = getattr(self, "_depth", None) if fresh else None
                    self._frames["fits"] = self._fits.update(top, hires=hi, depth=dep)
                    if dep is not None and self._fits.heights is not None and n % 2 == 0:
                        self._frames["depth"] = self._fits.heights.overlay(top, dep, self._fits.geom.drift)
                    n += 1
                    if n % 5 == 0:
                        sh = self._fits.sheet()
                        if sh is not None:
                            self._frames["textures"] = sh
                except Exception:
                    log.exception("fits update")
            time.sleep(1.0)

    # ---- the chain's rig interface ----------------------------------------------------------------------------
    def random_seed(self) -> int:
        return 0

    def reset(self, seed=0, count=0, shapes=None, colors=None):
        self._names.clear()
        self.ids = None
        t0 = time.time()
        while self.ids is None and time.time() - t0 < 10:
            time.sleep(0.1)

    def refresh(self, ids=None):
        pass                                        # the script looks at the table itself; the world follows it

    def world(self) -> dict:
        w = dict(self._world)
        w["ext"] = {**w.get("ext", {}), "phase": self.phase, "lines": self.lines[-6:]}
        return w

    def frames(self, highlight=None) -> dict:
        out = {k: v for k, v in self._frames.items()}
        if self.view is not None and self._td is not None:
            try:
                out["overlay"] = self._draw(self.view, highlight)
            except Exception:
                log.exception("planner picture")
        return out

    def obs(self, task, step):
        from src.chain.watchdog import Obs
        return Obs(step, 0.0, bool(self.outcome.get("grasp")), 0.0, None, 100.0)

    def _ensure_running(self):
        if self.thread is None or not self.thread.is_alive():
            self.outcome = {}
            self._start()

    def _wait(self, keys, timeout: float, lost_after: float | None = None):
        """Block the chain thread until the script reports one of `keys`; meanwhile run the chain's per-step hook
        (page frames, STOP) from here, never from the script's thread."""
        t0 = time.time()
        while True:
            with self.cond:
                if any(k in self.outcome for k in keys):
                    return dict(self.outcome)
                self.cond.wait(0.25)
            if self.stop:
                raise _stop_error()
            try:
                self.on_step()
            except BaseException:
                self.halt()                                   # STOP on the page: the script parks the arm
                raise
            if time.time() - t0 > timeout:
                raise SortError(f"no answer from the sort demo within {timeout:.0f} s (phase: {self.phase})")
            if lost_after and self._waiting_for_brick() and time.time() - getattr(self, "_seen_t", t0) > lost_after:
                raise SortError(f"the brick was not seen near its place for {lost_after:.0f} s (moved or dropped?)")

    def attempt_pick(self, task, strategy, fault, budget) -> dict:
        b = next((x for x in self.ids.bricks if x.id == task["brick"]), None)
        colour = b.color if b is not None else ""
        plate = None
        if task.get("goal"):
            g = next((x for x in self.ids.goals if x.id == task["goal"]), None)
            plate = PLATE_OF.get(getattr(g, "color", ""), getattr(g, "color", None))
        self.stop = False
        self._ensure_running()
        with self.cond:
            self.outcome = {}
        self._holding = bool(task.get("hold") and not plate)
        self._hold.clear()
        self.g.BIN_OF_BRICK = {colour: plate or "pink"}
        src = task.get("brick_source") or (b.source_id if b is not None else None)
        in_plate = any(w.get("name") == src and (w.get("in_plate") or w.get("tracker"))
                       for w in self._world.get("bricks", []))
        self.task = {**task, "colour": colour, "plate": "*" if self._holding else plate, "in_plate": in_plate}
        misses = 0
        try:
            while True:
                self._seen_t = time.time()
                o = self._wait(("grasp", "exhausted", "unreachable", "ended"), 150, lost_after=LOST_AFTER_S)
                if o.get("grasp"):
                    return {"ok": True, "detail": "sort demo: " + o["grasp_detail"].split(": ")[-1]}
                if o.get("exhausted") or o.get("unreachable") or o.get("ended"):
                    self.task, self._holding = None, False
                    return {"ok": False, "detail": "sort demo gave up: " + o.get("detail", self.phase)}
                misses += 1                         # a miss: the script tries the same brick again
                if misses >= 3:                     # its own 3-try count restarts when a miss nudges the brick
                    self.task, self._holding = None, False
                    return {"ok": False, "detail": f"sort demo missed {task['brick']} 3 times: "
                                                   + o.get("grasp_detail", "").split(": ")[-1]}
                with self.cond:
                    self.outcome = {}
        except SortError:
            self.task, self._holding = None, False   # the script goes back to waiting for a task
            raise

    def _place_on_table(self, task) -> dict:
        """A layout place (P#) on the table: the script holds the brick (paused); lower it at the place with the
        script's own IK, jaws turned so the brick's long side lies at the place's yaw (as its set_down does: high
        above the spot, down to 6 mm above where it was gripped, open, up). Then the script, resumed, does a short
        empty carry over the table centre at its carry height to end its trial (nothing is below it there)."""
        t0 = time.time()
        while not self._paused and time.time() - t0 < 60:
            if self.stop:
                raise _stop_error()
            self.on_step()
            time.sleep(0.2)
        if not self._paused:
            return {"ok": False, "detail": "the sort demo is not holding the brick"}
        arm, ss, iks = self.arm, self.ss, self.iks
        solver = iks.IK(arm.kin)
        xy = np.asarray(task["goal_xyz"][:2], float)
        yaw = float((task.get("params") or {}).get("yaw_rad", 0.0))
        jaw = np.array([-np.sin(yaw), np.cos(yaw), 0.0])     # jaws close across the long side
        z_drop = max(self._z_grip + 0.006, 0.010)
        self.phase = f"placing {task['brick']} at {task['goal']} on the table"
        hi, ih = solver.solve(np.r_[xy, 0.08], jaw, arm.cmd, vertical=0.02)
        lo, il = solver.solve(np.r_[xy, z_drop], jaw, hi)
        if max(ih["err_mm"], il["err_mm"]) > 12:
            return {"ok": False, "detail": f"{task['goal']} at {np.round(100 * xy, 1)} cm is out of reach (IK {il['err_mm']:.0f} mm)"}
        hi[5] = lo[5] = arm.cmd[5]
        arm.move(hi, 1.5)
        arm.move(lo, 0.9)
        lo[5] = hi[5] = arm.ticks(ss.LOAD, ss.GRIP_OPEN)[5]
        arm.move(lo, 0.4)
        arm.move(hi, 0.7)
        at = arm.kin.fk_xyz(arm.present())
        # resume: an empty carry over the table centre (a stand-in "plate" there), then the script's usual way back
        self._fake_plate = {"colour": "chain", "xy": np.array([0.225, 0.0]),
                            "poly": np.array([[0.215, -0.01], [0.235, -0.01], [0.235, 0.01], [0.215, 0.01]], np.float32)}
        self.g.BIN_OF_BRICK = {(self.task or {}).get("colour", ""): "chain"}
        if self.task is not None:
            self.task["plate"] = "chain"
        return {"ok": True, "detail": f"placed at {task['goal']} ({np.round(100 * xy, 1)} cm, yaw "
                                      f"{np.degrees(yaw):.0f} deg); jaws opened {100 * z_drop:.1f} cm up, now at "
                                      f"{np.round(100 * at, 1)} cm"}

    def place(self, task) -> dict:
        if self._holding and str(task.get("goal", "")).startswith("P"):    # a layout place on the table
            r = self._place_on_table(task)
            self._holding = False
            self._hold.set()                                  # the script ends its trial (empty carry), see above
            try:
                self._wait(("place", "ended"), 60)
            except SortError:
                pass
            finally:
                self.task, self._fake_plate = None, None
            with self.cond:
                self.outcome = {}
            return r
        if self._holding:                                     # after an inspection: tell the paused script the plate
            g = next((x for x in self.ids.goals if x.id == task.get("goal")), None)
            plate = PLATE_OF.get(getattr(g, "color", ""), getattr(g, "color", None))
            colour = (self.task or {}).get("colour", "")
            self.g.BIN_OF_BRICK = {colour: plate or "pink"}
            if self.task is not None:
                self.task["plate"] = plate
            self._holding = False
            self._hold.set()
        try:
            o = self._wait(("place", "ended"), 120)
        finally:
            self.task = None
        ok = bool(o.get("place"))
        with self.cond:
            self.outcome = {}
        return {"ok": ok, "detail": "sort demo: " + o.get("place_detail", o.get("detail", self.phase))}

    # ---- IK investigate: station_capture.py's inspection loop, with an early exit ----------------------------------
    # version 0 (auto-sort): tilt 0 only, short settle; 1: tilts 0 and -15 (the capture's); 2: as 1, two frames a view
    SETTLE = {0: 0.3, 1: 0.5, 2: 0.5}

    def _station(self):
        """station_capture.py (the loop that collects the classifiers' data, ~/station_capture.py) imported as is:
        its STATION pose, station_poses() (rolls -140..140 step 35, tilts 0/-15 with the jaw tips kept by IK),
        its side D415 reader and side_crop(). The crops are the ones the classifiers are trained on."""
        if getattr(self, "_st", None) is None:
            sc = importlib.import_module("station_capture")
            lab = self.dir / "so101-lab"
            kin = sc.L.Kin(str(lab / "assets/so101/menagerie/so101.xml"),
                           str(lab / "calibration/latest_follower_arm.json"), floor_z_m=-0.01)
            groups, rolls, tilts = sc.station_poses(kin, types.SimpleNamespace(rolls="-140:140:35", tilts="0,-15"),
                                                    say=self._print)
            side = None if self.fake else sc.RealSense(sc.L.SIDE_SERIAL, "bgr8", "side")
            self._st = (sc, kin, groups, side)
        return self._st

    def _side_frame(self):
        sc, kin, groups, side = self._station()
        if side is not None:
            return side.frame()                               # BGR 1280x720, as the capture stores it
        top = self.cams.grab()[0]                             # fake rig: a still picture stands in
        return cv2.cvtColor(top, cv2.COLOR_RGB2BGR)

    def investigate(self, brick_id, brick_source, version=1, extra_frames=0) -> dict:
        """The paused script holds the brick: carry it via the loading pose to station_capture's STATION pose, sweep
        the wrist through the capture's rolls (and tilts), and score every side-camera crop (side_crop) with PatchCore
        and the mark classifier. Early exit: as soon as a view shows a circle or a cross (classifier >= 0.8) or a
        PatchCore defect, and a second frame at that pose agrees, the sweep stops. Then back where the script paused."""
        from src.chain.inspect_auto import AutoInspector, report
        t0 = time.time()
        while not self._paused and time.time() - t0 < 60:     # the grasp may still be finishing
            if self.stop or (self.thread is not None and not self.thread.is_alive()):
                break
            self.on_step()
            time.sleep(0.2)
        if not self._paused or self.arm is None or self.cams is None:
            return {"brick": brick_id, "verdict": "error", "reason": "the sort demo is not holding the brick"}
        if self.inspector is None:
            self.phase = "loading PatchCore and the mark classifier"
            self.inspector = AutoInspector(*self.inspect_paths, device=self.inspect_device)
        sc, kin, groups, _ = self._station()
        arm, ss, TPD = self.arm, self.ss, sc.TPD
        colour = (self.task or {}).get("colour", "")
        settle = self.SETTLE.get(version, 0.5)
        frames = 2 if version >= 2 else 1
        use = groups[:1] if version == 0 else groups
        hold = arm.cmd.copy()
        load = arm.ticks(ss.LOAD, float(arm.kin.ticks_to_m100(arm.cmd)[5]))
        views, found = [], None
        evid = []                                             # (view name, crop RGB, the models' result) per frame

        def score(bgr):
            crop, box, how = sc.side_crop(bgr, colour, sc.SIDE_ROI)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            self._frames["inspect"] = cv2.cvtColor(cv2.resize(bgr, (640, 360)), cv2.COLOR_BGR2RGB)
            self._frames["p_inspect"] = rgb
            res = self.inspector.inspect(rgb, colour)
            m = getattr(self.inspector, "last_mask", None)
            shown = rgb.copy()                                # what the models got: background removed
            if m is not None:
                shown[~m] = (shown[~m] * 0.25).astype(np.uint8)
            x, y, side = box
            big = cv2.resize(bgr, (640, 360))
            cv2.rectangle(big, (x // 2, y // 2), ((x + side) // 2, (y + side) // 2), (0, 0, 255), 2)
            evid.append((cur[0], shown, res, big))
            return rgb, res, how
        cur = [""]

        def hit(r):
            mark = r["label"] in ("circle", "cross") and r["mark_p"] >= 0.8
            return mark if self.decide == "yolo" else (mark or r["pc_verdict"] == "defect")
        try:
            self.phase = f"inspecting {brick_id} at the station (side camera)"
            arm.move(load, 1.2)
            for tilt, q, rolls in use:
                # station_capture.capture(): to the tilt's first pose, then its sag correction (catch up, hold_at,
                # capped at SAG_MAX_TICKS), and every roll from the corrected pose. Without it the loaded arm sagged
                # and the brick sat ~3 cm low, half out of the side picture (05:30, station-inspection thread)
                first = q.copy()
                first[4] = q[4] + rolls[0] * TPD
                first[5] = arm.cmd[5]
                turn = float(np.abs(first[:5] - arm.cmd[:5]).max()) / TPD
                arm.move(first, max(0.4, 1.875 * turn / 90.0))
                t_c = time.monotonic()
                while time.monotonic() - t_c < 1.2 and np.abs(arm.present()[:4] - arm.cmd[:4]).max() > 20:
                    time.sleep(0.05)
                corr = np.asarray(arm.hold_at(first.copy()), float)
                cap = float(getattr(sc, "SAG_MAX_TICKS", 60.0))
                corr[:4] = first[:4] + np.clip(corr[:4] - first[:4], -cap, cap)
                try:
                    tip = kin.fk(arm.present()) if hasattr(kin, "fk") else None
                    self._print(f"[chain] station tilt {tilt:+.0f}: sag correction {np.round(corr[:4] - first[:4]).tolist()} ticks"
                                + (f", jaw tips z {100 * float(np.asarray(tip).ravel()[2]):.1f} cm (training 8.8-10.6)" if tip is not None else ""))
                except Exception:
                    pass
                for roll in rolls:
                    tgt = corr.copy()
                    tgt[4] = q[4] + roll * TPD
                    tgt[5] = arm.cmd[5]
                    turn = float(np.abs(tgt[:5] - arm.cmd[:5]).max()) / TPD
                    arm.move(tgt, max(0.3, 1.875 * turn / 90.0))
                    time.sleep(settle)
                    name = f"tilt {tilt:+.0f} roll {roll:+.0f}"
                    cur[0] = name
                    crops, rs = [], []
                    for _ in range(frames + int(extra_frames)):
                        rgb, r, how = score(self._side_frame())
                        crops.append(rgb)
                        rs.append(r)
                    self.on_step()
                    if hit(rs[-1]):                           # confirm on one more frame at this pose
                        rgb, r2, how = score(self._side_frame())
                        crops.append(rgb)
                        if hit(r2):
                            found = (name, r2["label"])
                            views.append((name, crops))
                            break
                    views.append((name, crops))
                if found:
                    break
        finally:
            arm.move(np.append(kin.m100_to_ticks(np.r_[sc.STATION, 0])[:5], arm.cmd[5]), 0.8)
            arm.move(load, 1.2)
            arm.move(hold, 1.2)                               # back where the script paused: its carry starts there
        r = report(self.inspector, brick_id, views, f"station_v{version}", decide=self.decide)
        r["model"] = self.inspector.label
        r["views_seen"] = len(views)
        r["early_exit"] = f"{found[1]} at {found[0]}" if found else None
        if found:
            r["reason"] = f"early exit: {found[1]} at {found[0]} (confirmed on a second frame); " + r["reason"]
        try:
            r["evidence"] = self._save_evidence(brick_id, colour, evid, r)
        except Exception:
            log.exception("inspection evidence")
        return r

    PRE_MARK_P = 0.9                          # a face seen from above with a mark this sure decides without the station

    def pre_inspect(self, brick_id) -> dict | None:
        """Early decision from what the overhead camera has already seen (owner 05:10: "deproject + early reject from
        seen things"): the tracker's face textures of this brick (top / long / short, deprojected from the full-res
        overhead frames) through the mark classifier. A circle or cross on any face with >= PRE_MARK_P decides the
        brick before it is picked (no station sweep); else None (inspect at the station as before)."""
        fits = getattr(self, "_fits", None)
        if fits is None:
            return None
        tid = next((t for t, m in fits.info.items() if m.get("name") == brick_id), None)
        bank = fits.banks.get(tid) if tid is not None else None
        if bank is None:
            return None
        if self.inspector is None:
            from src.chain.inspect_auto import AutoInspector
            self.inspector = AutoInspector(*self.inspect_paths, device=self.inspect_device)
        faces = {}
        for kind in ("top", "long", "short"):
            tex = bank.fused(kind)
            if tex is not None and min(tex.shape[:2]) >= 12:
                faces[kind] = (tex, self.inspector.classify_face(tex))
        if not faces:
            return None
        kind, (tex, best) = max(faces.items(), key=lambda kv: kv[1][1]["mark_p"] if kv[1][1]["mark"] in ("circle", "cross") else 0)
        rep = {"brick": brick_id, "routine": "overhead faces", "faces": {k: v[1] for k, v in faces.items()},
               "decided_by": "classifier (overhead face textures)"}
        try:                                                  # evidence, as for the station
            import json as _json
            from datetime import datetime
            d = Path.home() / "so101-data/chain_inspections" / f"{datetime.now():%Y-%m-%d}" / f"{datetime.now():%H%M%S}_{brick_id}_overhead"
            d.mkdir(parents=True, exist_ok=True)
            for k, (t, r) in faces.items():
                cv2.imwrite(str(d / f"face_{k}.jpg"), cv2.cvtColor(t, cv2.COLOR_RGB2BGR))
            (d / "report.json").write_text(_json.dumps(rep, indent=1))
            rep["evidence"] = str(d)
        except Exception:
            log.exception("overhead evidence")
        if best["mark"] in ("circle", "cross") and best["mark_p"] >= self.PRE_MARK_P:
            return {**rep, "label": best["mark"], "verdict": "defect",
                    "reason": f"{best['mark']} {best['mark_p']:.2f} on the {kind} face seen from above: no station needed"}
        return {**rep, "label": None, "reason": "no sure mark on the faces seen from above: station inspection"}

    def _save_evidence(self, brick_id, colour, evid, r) -> str:
        """Every crop the models judged, with their numbers, on disk (~/so101-data/chain_inspections/<date>/<time>_<B#>/:
        crop_NN.jpg, frames.json, report.json, sheet.jpg) and as the page's frame 'inspect_sheet' (owner 04:55: "I want
        to see the evidence and model decisions per brick id")."""
        import json as _json
        from datetime import datetime
        d = Path.home() / "so101-data/chain_inspections" / f"{datetime.now():%Y-%m-%d}" / f"{datetime.now():%H%M%S}_{brick_id}"
        d.mkdir(parents=True, exist_ok=True)
        rows, tiles = [], []
        th = self.inspector
        for k, (view, rgb, res, side) in enumerate(evid):
            cv2.imwrite(str(d / f"crop_{k:02d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(d / f"side_{k:02d}.jpg"), side)      # the whole side picture (BGR) with the crop box
            rows.append({"n": k, "view": view, **res})
            t = cv2.resize(rgb, (200, 200), interpolation=cv2.INTER_AREA)
            t = cv2.copyMakeBorder(t, 0, 58, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            pc = res["anomaly"]
            pc_col = (200, 0, 0) if pc >= th.defect_min else (0, 140, 0) if pc <= th.clean_max else (200, 120, 0)
            mk_col = (200, 0, 0) if res["label"] in ("circle", "cross") else (0, 0, 0)
            for i, (txt, col) in enumerate(((view, (0, 0, 0)), (f"-> {res['label']}", mk_col),
                                            (f"PatchCore {pc:.2f}  cls {res['mark']} {max(res['mark_p'], res['clean_p']):.2f}", pc_col))):
                cv2.putText(t, txt, (4, 216 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            tiles.append(t)
        (d / "frames.json").write_text(_json.dumps(rows, indent=1))
        (d / "report.json").write_text(_json.dumps(r, indent=1, default=str))
        if tiles:
            cols = min(6, len(tiles))
            while len(tiles) % cols:
                tiles.append(np.full_like(tiles[0], 255))
            grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
            head = np.full((44, grid.shape[1], 3), 255, np.uint8)
            cv2.putText(head, f"{brick_id} ({colour}): {r.get('label')} / {r.get('verdict')}  by {r.get('decided_by')}  "
                              f"(clean <= {th.clean_max:.2f}, defect >= {th.defect_min:.2f})", (6, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
            sheet = np.vstack([head, grid])
            cv2.imwrite(str(d / "sheet.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
            self._frames["inspect_sheet"] = sheet
        return str(d)

    def _held_crop(self, top, colour):
        """The held brick in a top picture: pixels of its colour that changed since the look before the grasp
        (the brick has left the table and hangs in the jaws). Fake rig (still pictures): the brick where it lay."""
        hsv = cv2.cvtColor(top, cv2.COLOR_RGB2HSV)
        ranges = [(lo, hi) for lo, hi, name in getattr(self.iks, "HUES", []) if name == colour] or [(0, 180)]
        m = np.zeros(top.shape[:2], bool)
        for lo, hi in ranges:
            m |= (hsv[..., 0] >= lo) & (hsv[..., 0] < hi)
        m &= (hsv[..., 1] >= 110) & (hsv[..., 2] >= 60)
        if self._before is not None and self._before.shape == top.shape:
            m &= np.abs(top.astype(np.int16) - self._before.astype(np.int16)).sum(axis=2) > 40
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        if n > 1 and stats[1:, 4].max() >= 300:
            k = 1 + int(np.argmax(stats[1:, 4]))
            x, y, w, h = stats[k, :4]
        else:                                                 # fake rig: the brick where the script saw it
            b = next((b for b in self._world["bricks"] if b["name"] == (self.task or {}).get("brick_source")), None)
            if b is None or self._td is None or not b.get("px"):
                return None
            u, v = b["px"]
            side = 70
            img = self._td
            x0, y0 = int(max(u - side / 2, 0)), int(max(v - side / 2, 0))
            return img[y0:y0 + side, x0:x0 + side].copy()
        side = int(1.5 * max(w, h))
        cx, cy = x + w // 2, y + h // 2
        x0, y0 = max(cx - side // 2, 0), max(cy - side // 2, 0)
        return top[y0:y0 + side, x0:x0 + side].copy()

    def recover(self):
        self.task = None
        self._holding = False
        self._hold.set()

    def _policy_backend(self):
        lab = ckpt_label(self.checkpoint)
        pid = next((f"sort:{k}" for k, (c, _) in CHECKPOINTS.items() if c == self.checkpoint), "sort:s4")
        if "--scripted" in self.extra:
            return "sort:scripted", "sort demo: scripted grasp and release (IK only)"
        if "--release" in self.extra:
            return f"{pid}-release-script", f"sort demo: {lab} grasp, scripted release"
        return pid, f"sort demo: IK start -> {lab} grasp -> IK carry -> {lab} release (+ the script's fallbacks)"

    def _have(self, ckpt: str) -> bool:
        return ckpt == "s4" or (Path(ckpt).expanduser() / "config.json").is_file()

    def policy_options(self):
        gp = CHECKPOINTS["grabplus"][0]
        miss = "" if self._have(gp) else f"run scripts/pull_grabplus.sh --intel ({gp} missing)"
        return [("sort:s4", "sort demo: s4 grasp + s4 release (script fallbacks)", True, ""),
                ("sort:s4-release-script", "sort demo: s4 grasp, scripted release", True, ""),
                ("sort:grabplus", "sort demo: GRAB+ grasp + GRAB+ release (script fallbacks)", not miss, miss),
                ("sort:grabplus-release-script", "sort demo: GRAB+ grasp, scripted release", not miss, miss),
                ("sort:scripted", "sort demo: scripted grasp and release (IK only)", True, "")]

    def set_policy(self, pid: str) -> str:
        pid = {"sort:release-script": "sort:s4-release-script"}.get(pid, pid)
        name, _, rest = pid.removeprefix("sort:").partition("-")
        if name == "scripted":
            ckpt, extra = self.checkpoint, ["--scripted"]
        elif name in CHECKPOINTS and rest in ("", "release-script"):
            ckpt, extra = CHECKPOINTS[name][0], (["--release", "script"] if rest else [])
        else:
            raise SortError(f"unknown policy {pid}")
        if not self._have(ckpt):
            raise SortError(f"no checkpoint at {ckpt}: run scripts/pull_grabplus.sh --intel")
        self.checkpoint, self.extra = ckpt, extra
        self.stage_backends["policy"] = self._policy_backend()
        self.halt()
        if self.thread is not None:
            self.thread.join(timeout=30)
        self.outcome = {}
        self._start()
        return dict((o[0], o[1]) for o in self.policy_options())[pid]

    def arm_status(self) -> dict:
        a = self.arm
        return {"armed": bool(getattr(a, "torque", False)) if a is not None else False, "fake": self.fake,
                "phase": self.phase}

    def halt(self, estop: bool = False):
        self.stop = True
        self.task = None
        self._holding = False
        self._hold.set()
        with self.cond:
            self.cond.notify_all()
        if estop and self.arm is not None and not self.fake:
            try:
                self.arm.bus.disable_torque_all()
            except Exception:
                log.exception("e-stop torque off")


def _stop_error():
    from src.chain.rig_real import Halted
    return Halted()
