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
GHOST_S = 20.0             # brickd 12-06: a brick out of sight is kept (hidden) this long, then dropped from the planner's IDs
STILL_WORLD_S = 1.0
# owner 13:12 "make it more temporally stable and don't just forget ones / allow lower confidence": with detection on
# every frame (detect_now) a brick missing from one frame lost its ID and the brick in the gripper made a new ID at
# every spot it passed (B32 after 3 min for ~6 bricks). Tracks with hysteresis instead (StableBricks):
TRK_CONFIRM = 3          # a new brick shows after this many sightings ...
TRK_CONFIRM_S = 2.0      # ... within this long (a passing arm / held brick never gets there)
TRK_KEEP_S = 8.0         # a confirmed brick not seen stays this long (a hand took it away: gone after 8 s)
TRK_KEEP_PLATE_S = 30.0  # bricks in a plate (seen by the tracker, piled, colour flickers) stay longer
TRK_ARM_R = 0.10         # (owner 13:30 "shows extra bricks": arm parts / cables at the gripper read as bricks)
TRK_CONFIRM_WEAK = 4     # bricks only the chain's tracker sees (not the script's finder) or in a plate: more sightings
TRK_CONFIRM_WEAK_S = 2.5   # owner 13:41 "more aggressive at startup, middle between before and now" (was 6 in 3 s)
TRK_START_S = 4.0          # the first seconds after a (re)start: every brick seen twice shows at once
TRK_SAME_M = 0.035       # same-colour match radius (was 4 cm: neighbours swapped IDs, owner 13:31)         # m: around the gripper (arm busy) nothing is created or moved; bricks there stay put (occluded)                                                               # world refresh while idle


def _rig_error_base():
    try:
        from src.chain.rig_real import RigError
        return RigError
    except Exception:
        return RuntimeError


class SortError(_rig_error_base()):
    """A failed attempt the chain handles like any rig error (the watchdog, then Gemma, decide what's next)."""


def already_there(cmd, target, tol=2.0) -> bool:
    """A move to where the arm already is (every joint within tol ticks, 0.2 deg): nothing to do."""
    try:
        return cmd is not None and float(np.abs(np.asarray(target, float) - np.asarray(cmd, float)).max()) <= tol
    except (TypeError, ValueError):
        return False


PC_SURE = 0.97         # one PatchCore frame this high is a sure defect (defect_min 0.676; clean side views 0.2-0.4)
WONT_TAKE_S = 20.0     # the script sits in its brick search this long with a task: it won't take that brick
LOST_AFTER_S = 5.0     # a missed brick not seen again near its place this long: give up on it (was 15 s: 04:29 the
                       # run stood 15 s after every miss that pushed the brick away; the script looks ~1 per second)


class _Stop(BaseException):
    pass


class _HandFound(Exception):
    """The hand camera already saw a confirmed mark: skip the station turns."""


# Grasp/release checkpoints the sort script can run (its `-c`; checkpoint_path accepts a short name or a folder).
# GRAB+ (2026-12-06): s4 trained on with 1x2 / 1x4 / 2x2 plates, bricks on their side, everywhere the arm reaches and
# tight spots (Modal run sk1_grabplus_all_s4init_26k), same inputs, outputs and prompts as s4. Sim grid eval, same
# 108 trials: grasp 78 % vs s4 43 % (step 10000).
# s4-low (2026-12-06): s4 finetuned 10k steps on a calm teacher (low grasp, one straight 0.10 m/s descent, jaws closed
# over a 0.5 s ramp, release at rim + 8 cm; Modal run s4low_v1_s4init_10k), same inputs, outputs and prompts as s4.
# Cheap grid (48 trials): grasp 69 % / placed 44 % vs GRAB+ 10k 71 / 35, s4 31 / 25.
# XO (2026-12-06): s4 trained on all four pieces (nav_pick, grasp, nav_place, release) with the hand camera AND the
# canonical z=0 top-down view carrying a green X on the brick / blue O on the target (Modal run
# sk1_xo_realcam_s4init_30k). The policy that does "more" of the task: `sort:xo` lets it navigate too (see "XO" below);
# `sort:xo-ik` keeps the IK approach and carry and uses only its grasp and release. Sim grid: navigating itself grasp
# 32 % / placed 8 % (nav 22 mm off the X, 35 mm off the O); grasp/release only 62 % / 22 %.
# owner 13:08 "just switch to the f32 version": GRAB+ 10k runs as its OpenVINO IR on the iGPU at f32 (findings/
# 2026-12-06-grabplus-openvino.md: 259 vs 357 ms per chunk, same actions; f16 on the GPU is wrong). The folder holds
# the checkpoint's files (symlinks) + openvino/; SO101_OV_PRECISION=f32 is the default below. grabplus_torch = PyTorch XPU.
# owner 13:14 "then switch to f16 if it's fixed": grabplus = the fixed f16 IR (118 vs 261 ms f32 vs 285 ms PyTorch,
# actions within the noise; findings/2026-12-06-grabplus-openvino.md); grabplus_f32 / grabplus_torch to go back.
CHECKPOINTS = {"s4": ("s4", "s4"), "grabplus": ("~/so101-models/grabplus10k_ov_f16fix", "GRAB+"),
               "grabplus_f32": ("~/so101-models/grabplus10k_ov_f32", "GRAB+ (OpenVINO f32)"),
               "grabplus_torch": ("~/so101-models/grabplus_latest", "GRAB+ (PyTorch)"),
               "s4low": ("~/so101-models/s4low_latest", "s4-low"), "xo": ("~/so101-models/xo_latest", "XO")}
PULL = {k: f"scripts/pull_grabplus.sh --model {k} --intel" for k in ("grabplus", "s4low", "xo")}

# ---- XO on the real arm: what its training data did (src/data/gen_skill_segments.py, src/data/skill_eval.py) -------
XO_PROMPTS = {"nav_pick": "move above the brick at the green crosshair", "grasp": "grasp the brick below the gripper",
              "nav_place": "carry the brick above the blue-circled bin", "release": "release the brick into the box"}
XO_HOME_M100 = np.array([-18.5, -97.0, 98.4, 63.2, -7.2])  # nav_pick's start: the real Build home REAL_HOME_RAD (80 %
                                                         # of its data; ~the rest pose), shoulder 3 off its stop
XO_OPEN_M100 = 32.4                                       # jaws at grasp_open 0.45 rad (the script's SIM_GRIP_START)
XO_SETTLE_EPS, XO_SETTLE_N, XO_MIN_NAV, XO_MAX_NAV = .004, 8, 15, 240   # skill_eval's end rule for a nav piece (rad)
XO_TOUCHUP_PICK = 0.020    # m: nav_pick ended further than this from the s4 start (xy): IK finishes it (the grasp's
                           # data started up to 2 cm off)
XO_TOUCHUP_PLACE = 0.030   # m: nav_place further than this from the drop spot: IK finishes it (release drift cut: 7 cm)
XO_MAX_STEP_DEG = 3.0      # per 30 Hz step while XO navigates (the script's own limit is 4)


def ckpt_label(ckpt: str) -> str:
    """The model's short name; a checkpoint folder given by path is named by its family (s4low_* -> s4-low)."""
    lab = next((lab for c, lab in CHECKPOINTS.values() if c == ckpt), None)
    return lab or next((CHECKPOINTS[k][1] for k in ("s4low", "grabplus") if k in str(ckpt)),
                       "XO" if is_xo(ckpt) else Path(ckpt).name)


def is_xo(ckpt) -> bool:
    n = Path(str(ckpt)).expanduser()
    n = (n.resolve() if n.is_symlink() else n).name if n.exists() else n.name
    return str(ckpt) == CHECKPOINTS["xo"][0] or n.startswith(("xo_", "sk1_xo")) or "_xo_" in n


class StableBricks:
    """Per-frame detections -> temporally stable bricks. Match by colour within 4 cm (any colour within 1.5 cm: red/
    orange flicker), smooth small moves, confirm after TRK_CONFIRM sightings, keep a confirmed brick TRK_KEEP_S after
    its last sighting (forever while the gripper is over it), ignore detections at the gripper while the arm works."""

    def __init__(self):
        self.tracks: list[dict] = []
        self.t0 = None

    def drop_near(self, xy, r=0.05):
        if xy is not None:
            xy = np.asarray(xy, float)[:2]
            self.tracks = [t for t in self.tracks if np.hypot(*(t["xy"] - xy)) > r]

    def update(self, dets: list, now: float, arm_xy=None) -> list:
        """dets: [(brick dict with xy/colour, size)] -> the same shape, stable."""
        arm_xy = None if arm_xy is None else np.asarray(arm_xy, float)[:2]
        if self.t0 is None:
            self.t0 = now
        start = now - self.t0 < TRK_START_S
        near_arm = lambda xy: arm_xy is not None and np.hypot(*(np.asarray(xy, float) - arm_xy)) < TRK_ARM_R
        dets = [d for d in dets if not near_arm(d[0]["xy"])]
        used_t, used_d = set(), set()
        for same, lim in ((True, TRK_SAME_M), (False, 0.012), ("plate", 0.025)):
            pairs = sorted((float(np.hypot(*(t["xy"] - np.asarray(d[0]["xy"], float)))), ti, di)
                           for ti, t in enumerate(self.tracks) for di, d in enumerate(dets)
                           if (t["colour"] == d[0]["colour"] if same is True else
                               (d[0].get("in_plate") and t["b"].get("in_plate")) if same == "plate" else True))
            for dist, ti, di in pairs:
                if dist >= lim or ti in used_t or di in used_d:
                    continue
                t, (b, size) = self.tracks[ti], dets[di]
                xy = np.asarray(b["xy"], float)
                t["xy"] = t["xy"] + 0.35 * (xy - t["xy"]) if dist < 0.01 else xy     # jitter averaged, real moves jump
                t["b"], t["size"], t["last"] = {**b, "xy": t["xy"]}, size or t["size"], now
                t["hits"] += 1
                t["weak"] = t["weak"] and bool(b.get("tracker") or b.get("in_plate"))
                if t["hits"] >= (2 if start else TRK_CONFIRM_WEAK if t["weak"] else TRK_CONFIRM):
                    t["ok"] = True
                used_t.add(ti)
                used_d.add(di)
        for di, (b, size) in enumerate(dets):
            if di not in used_d:
                self.tracks.append({"xy": np.asarray(b["xy"], float), "colour": b["colour"], "b": dict(b), "size": size,
                                    "hits": 1, "first": now, "last": now, "ok": TRK_CONFIRM <= 1,
                                    "weak": bool(b.get("tracker") or b.get("in_plate"))})
        keep = []
        for t in self.tracks:
            age = now - t["last"]
            if t["ok"]:
                if age < (TRK_KEEP_PLATE_S if t["b"].get("in_plate") else TRK_KEEP_S) or near_arm(t["xy"]):
                    keep.append(t)
            elif now - t["first"] < (TRK_CONFIRM_WEAK_S if t["weak"] else TRK_CONFIRM_S):
                keep.append(t)
        self.tracks = keep
        return [(t["b"], t["size"]) for t in self.tracks if t["ok"]]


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
                 inspect_device: str = "auto", residual_gain: float = 0.6, checkpoint: str = "s4",
                 grasp_lower_mm: float = 0.0):
        self.on_step = on_step
        # the grasp/release checkpoint the script loads (`-c`): "s4", "grabplus" (~/so101-models/grabplus_latest,
        # scripts/pull_grabplus.sh) or a folder with config.json
        self.checkpoint = CHECKPOINTS.get(checkpoint, (checkpoint,))[0]
        self.xo_nav = is_xo(self.checkpoint)  # XO navigates itself (sort:xo); False = IK nav, XO grasp/release (xo-ik)
        self._xo_src = self._xo_dst = None    # m: where XO's X (brick) / O (drop spot) go in its top view
        self._xo_pick_done = False            # nav_pick done: the script's move to plan['start'] + hold_at are skipped
        self._xo_carry = None                 # the carry_and_release frame whose waypoint moves XO replaced
        self._xo_ik = None
        self.xo_stats: list = []              # per nav piece: steps, error, touch-up        # Grasp residual (2026-12-06): 42 real s4 grasps closed 12 mm short in x on average (hits and misses alike;
        # in sim s4 closes centred, so it is a sim-to-real offset); misses add 9-15 mm of spread. Below RES_Z_ON the
        # commanded gripper point is pulled toward the brick centre the script chose (its map: fitted to where
        # operators closed the gripper) by gain * weight(z).
        self.residual_gain = float(residual_gain)
        # Grasp deeper (owner 2026-12-06 09:00, s4-low: "just doesn't grab low enough"): the script's FK says it closes
        # at 0.3 cm, but the loaded arm sags 3-5 mm and the elbow zero is ~5 deg off, so the jaws close higher than the
        # model thinks. Below RES_Z_ON the commanded gripper point of a grasp chunk goes down by up to this much
        # (full below RES_Z_FULL); the script's floor guard still holds it above the table.
        self.grasp_lower = float(grasp_lower_mm) / 1000.0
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
        # f32, not f16: the GRAB+ 10k IR (~/so101-models/grabplus10k_ov, export.json) on the GPU at f16 gives actions off
        # by up to 4.5 (f32: 0.002; openvino#40374), so a checkpoint folder with an openvino/ IR ran garbage silently.
        # (A folder without an IR, e.g. grabplus_latest / s4low_latest / xo_latest, runs PyTorch XPU bf16 as before.)
        self._ov_prec_forced = os.environ.get("SO101_OV_PRECISION")    # set by hand before the start: always wins
        for k, v in (("SO101_POLICY_BACKEND", "openvino"), ("SO101_OV_DEVICE", "GPU"), ("SO101_OV_PRECISION", "f32")):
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
        self._world_lock = threading.Lock()                   # the script's search and detect_now() both update the world
        self._stable = StableBricks()
        self._ghost_t: dict = {}                 # source name -> when it went out of sight (GHOST_S)
        self._nb_max = 0                         # highest B# handed out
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
        self._orig_plan_start = self.iks.plan_start
        self.iks.plan_start = self._plan_start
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
            rig._pol = cache[path]
            return cache[path]
        g.Policy = policy
        Arm = g.ss.Arm

        class Captured(Arm):
            def __init__(self, a):
                super().__init__(a)
                rig.arm = self

            def move(self, target_ticks, seconds, max_step_deg=None):     # XO: its own nav instead of IK moves
                f = sys._getframe(1)
                if rig._xo_move_hook(self, target_ticks, f):
                    return None
                # owner 12-06 08:35 ("why go home between two bricks"): after a drop-off the script asks three times
                # for the loading pose, twice while already there (the --no-survey wait and "up in front first"
                # before the next brick); each still took its full 1.5-1.8 s of min-jerk steps to the same spot
                if already_there(self.cmd, target_ticks):
                    return None
                rig._lift_after_release(self, f)
                out = super().move(target_ticks, seconds, max_step_deg)
                rig._after_move(self, target_ticks, f)
                return out

            def hold_at(self, target_ticks, *a, **k):
                if rig._xo_hold_hook(target_ticks, sys._getframe(1)):
                    return self.cmd.copy()
                return super().hold_at(target_ticks, *a, **k)

            def present(self):                                   # every reading the script takes, kept for the twin
                t = super().present()
                rig._present = (np.asarray(t, float).copy(), time.time())
                return t
        rig._start_twin_feed()
        if self.fake:
            self._install_fakes()
            FakeP = g.Policy
            g.Policy = lambda path, device, cal: rig._wrap_policy(FakeP(path, device, cal))
        else:
            g.ss.Arm = Captured
        Cams = g.Cameras

        class CapturedCams(Cams):                                # the script's cameras, for the inspection
            # Owner 10:07 "camera just hung itself again and with that the whole tracking state": STOP ends main(),
            # whose cleanup closed the cameras; the live stream and the tracker then sat on the last picture until
            # the next task restarted the script. Now one camera object for the whole run: the next main() gets the
            # same open cameras back and close() leaves them running (the process exit frees them).
            def __new__(cls, *a, **k):
                live = rig.cams
                if live is not None and getattr(live, "_alive", False):
                    return live
                return super().__new__(cls)

            def __init__(self, *a, **k):
                if getattr(self, "_alive", False):
                    return
                # the overhead D415 at 1920x1080 + depth; the script still gets its 1280x720 (topcam_hires)
                from src.chain.topcam_hires import patched_pipeline
                with patched_pipeline(rig._on_hires):
                    super().__init__(*a, **k)
                self._alive = True
                rig.cams = self

            def close(self):
                pass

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

    def _ov_precision(self, ckpt) -> str:
        """f16 only for an IR made by f16fix_save.py (openvino/f16fix.json: the GPU's fused f16 projection kept apart,
        docs/bench/2026-12-06_1330_grabplus_ov_f16fix); any other IR runs f32 (GPU f16 is wrong for GRAB+)."""
        if getattr(self, "_ov_prec_forced", None):
            return self._ov_prec_forced
        try:
            fixed = (Path(str(ckpt)).expanduser() / "openvino" / "f16fix.json").exists()
        except Exception:
            fixed = False
        return "f16" if fixed else "f32"

    def _argv(self):
        a = ["grasp", "-c", self.checkpoint, "--go", "--sort", "--trials", "100000", "--view-port", "8790", "--device", self.device]
        if not self.survey:
            a.append("--no-survey")          # wait at the loading pose instead of turning away between bricks
        if self.fake:
            a += ["--hz", "120", "--log", str(self.dir / "flowtest/chain.csv")]
            (self.dir / "flowtest").mkdir(exist_ok=True)
        return a + self.extra

    def _start(self):
        # owner 12:58 "tracking froze, cameras stuck": _find_bricks adopts only the script's view object; a restarted
        # script (after STOP) builds a NEW view, so the old one never matched again and the world/tracker stayed frozen
        self.view = None
        os.environ["SO101_OV_PRECISION"] = self._ov_precision(self.checkpoint)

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
                if self.stop and not self.estop and not self.fake:
                    threading.Thread(target=resume, args=(threading.current_thread(),), daemon=True).start()

        def resume(ended):
            """After a STOP (not an e-stop) the script waits again, parked, so the table keeps being scanned: the
            planner's bricks come from its finder (owner 10:22: "does it not continuously rescan the scene?")."""
            time.sleep(2.0)
            if self.thread is ended and not ended.is_alive() and not self.estop:
                with self.cond:
                    self.outcome = {}
                self._print("[chain] stopped: the sort demo waits again (arm parked), the table keeps being scanned")
                self._start()
        self.stop = False
        self._stop_sent = False
        self.thread = threading.Thread(target=run, daemon=True, name="sort-demo")
        self.thread.start()

    # ---- grasp residual: nudge s4's descent toward the brick centre ---------------------------------------------
    RES_Z_ON, RES_Z_FULL, RES_MAX = 0.06, 0.03, 0.02          # m: start, full strength, largest shift per action

    def _wrap_policy(self, pol):
        orig = pol.chunk
        # XO sees the top camera too, so the script's Policy takes it for a real-data policy (`sim = not top and ...`:
        # no radians conversion, 25 actions, "pick up the ..." prompts). It is sim-trained like s4: same convention.
        xo = bool(getattr(pol, "keys", [None])[0]) and getattr(pol, "hw", {}).get(pol.keys[1]) == (192, 256)
        if xo:
            pol.sim, pol.xo = True, True

        from src.chain import chipstat
        pdev = "GPU (OpenVINO)" if getattr(pol, "ov", None) is not None else chipstat.dev_label(getattr(pol, "device", ""))
        pname = f"grasp policy ({ckpt_label(self.checkpoint)}, SmolVLA)"

        def chunk(top, hand, state, prompt):
            if xo:                                                # its top input: the canonical view + X / O
                top = self._xo_top(top, prompt)
            with chipstat.timed(pname, pdev):
                acts = orig(top, hand, state, prompt)
            if "grasp" in str(prompt) and self.residual_gain > 0 and self._target_xy is not None and self.arm is not None:
                try:
                    acts = self._residual(np.array(acts, float))
                except Exception:
                    log.exception("grasp residual")
            if "grasp" in str(prompt) and self.grasp_lower > 0 and self.arm is not None:
                try:
                    acts = self._lower(np.array(acts, float))
                except Exception:
                    log.exception("grasp lower")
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

    # ---- XO: the policy navigates too (sort:xo) ------------------------------------------------------------------
    # The script stays as it is; its IK moves are taken over where XO's data had a nav piece:
    #   main(): arm.move(plan['high'])   -> to the Build home (jaws open), then XO nav_pick with the X on the brick
    #           (prompt "move above the brick at the green crosshair") until its commands settle; IK finishes it only
    #           if it ends > XO_TOUCHUP_PICK off the s4 start or goes too low. The following move to plan['start']
    #           and hold_at are skipped. Then the script's own grasp loop runs XO (s4's grasp prompt, X still drawn).
    #   carry_and_release(): the three IK waypoint moves -> XO nav_place from the station (the inspection leaves the
    #           arm there in XO mode, as in the data) with the O on the drop spot; IK finishes it beyond
    #           XO_TOUCHUP_PLACE. Then the script's own release loop runs XO (O drawn).
    # The top input is the canonical z=0 top-down view of the live frame (docs/TOPDOWN_CONVENTION.md: the training-
    # convention camera + the measured drift), X / O at the target's xy, 256x256 INTER_AREA + JPEG q90 as in training.
    def _xo_top(self, raw, prompt):
        from src.sim.real_align import (TOPDOWN_SIZE, annotate_top_source_goal, load_top_camera, topdown_H_raw,
                                        world_to_topdown_pixel)
        geom = getattr(getattr(self, "_fits", None), "geom", None)
        if geom is not None:
            H = topdown_H_raw(geom._cam, 0.0) @ geom.drift
        else:
            if getattr(self, "_xo_H", None) is None:
                self._xo_H = topdown_H_raw(load_top_camera(), 0.0)
            H = self._xo_H
        td = cv2.warpPerspective(np.ascontiguousarray(raw), H, (TOPDOWN_SIZE, TOPDOWN_SIZE))
        pick = prompt in (XO_PROMPTS["nav_pick"], XO_PROMPTS["grasp"])
        src, dst = (self._xo_src, None) if pick else (None, self._xo_dst)
        td = annotate_top_source_goal(td, src_uv=None if src is None else world_to_topdown_pixel(src),
                                      dst_uv=None if dst is None else world_to_topdown_pixel(dst))
        self._frames["xo_top"] = td
        small = cv2.resize(td, (256, 256), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(small[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy() if ok else small

    def _xo_move_hook(self, arm, target, f) -> bool:
        """True = this move of the script was done by XO instead (see above)."""
        if not self.xo_nav or self.fake or self.stop or getattr(self, "_pol", None) is None:
            return False
        try:
            name = f.f_code.co_name
            if name == "main":
                plan = f.f_locals.get("plan")
                if isinstance(plan, dict):
                    if target is plan.get("high"):
                        self._xo_nav_pick(arm, plan)
                        return True
                    if target is plan.get("start") and self._xo_pick_done:
                        return True
            elif name == "carry_and_release" and "pnt" in f.f_locals and "how" not in f.f_locals:
                if self._fake_plate is not None:              # the empty carry after a table placement: IK
                    return False
                if self._xo_carry is f:                       # 2nd / 3rd waypoint: XO already carried it
                    return True
                plate, carry = f.f_locals.get("plate"), f.f_locals.get("carry")
                if plate is None or carry is None:
                    return False
                self._xo_carry = f
                self._xo_nav_place(arm, np.asarray(plate["xy"], float), float(carry))
                return True
        except (KeyboardInterrupt, _Stop):
            raise
        except Exception:
            log.exception("XO nav: the script's IK move instead")
            self._print("[chain] XO nav failed (see the log): the script's IK move instead")
        return False

    def _xo_hold_hook(self, target, f) -> bool:
        if self.xo_nav and not self.fake and self._xo_pick_done and f.f_code.co_name == "main":
            plan = f.f_locals.get("plan")
            if isinstance(plan, dict) and target is plan.get("start"):
                self._xo_pick_done = False
                return True
        return False

    def _xo_settled(self, hist) -> bool:
        if len(hist) < max(XO_MIN_NAV, XO_SETTLE_N):
            return False
        return float(np.max(np.abs(np.diff(np.asarray(hist[-XO_SETTLE_N:]), axis=0)))) < XO_SETTLE_EPS

    def _xo_run(self, arm, prompt, grip_ticks, abort):
        """One nav piece: XO chunks (20 actions at 30 Hz), the gripper held at grip_ticks, every step through the
        script's safety filter, until the commands settle (skill_eval's rule), XO_MAX_NAV steps, or abort(xyz)."""
        pol, hz = self._pol, 30.0
        hist, steps, lat = [], 0, []
        while steps < XO_MAX_NAV:
            self._check_stop()
            top, hand = self.cams.grab()
            state = arm.kin.ticks_to_m100(arm.present())
            t0 = time.time()
            acts = np.asarray(pol.chunk(top, hand, state, prompt), float)
            lat.append(time.time() - t0)
            for x in acts[:20]:
                tick0 = time.time()
                t = np.asarray(arm.kin.m100_to_ticks(x), float)
                t[5] = grip_ticks
                safe, floor = arm.kin.filter_safe_ticks(arm.cmd, t, XO_MAX_STEP_DEG)
                arm.bus.write_goal_positions_ticks(safe)
                arm.cmd = safe
                steps += 1
                hist.append(np.asarray(self.g.m100_to_sim(arm.kin.ticks_to_m100(safe), pol.cal), float)[:5])
                if floor or abort(arm.kin.fk_xyz(np.asarray(arm.present(), float))):
                    return steps, "too low" if not floor else "floor guard", lat
                if self._xo_settled(hist):
                    return steps, "settled", lat
                if steps >= XO_MAX_NAV:
                    break
                time.sleep(max(0.0, 1.0 / hz - (time.time() - tick0)))
        return steps, f"{XO_MAX_NAV} steps", lat

    def _xo_report(self, piece, steps, why, lat, err_mm, dz_mm, touch):
        rec = {"t": round(time.time(), 1), "piece": piece, "steps": steps, "end": why, "err_mm": round(err_mm, 1),
               "dz_mm": round(dz_mm, 1), "touch_up": touch, "chunk_s": round(float(np.mean(lat or [0])), 2)}
        self.xo_stats.append(rec)
        del self.xo_stats[:-50]
        self._print(f"[chain] XO {piece}: {steps} steps ({why}), ended {err_mm:.0f} mm off the target, height "
                    f"{dz_mm:+.0f} mm; {'IK touch-up' if touch else 'no touch-up'}; {rec['chunk_s']:.2f} s per chunk")

    def _xo_nav_pick(self, arm, plan):
        self._xo_carry, self._xo_pick_done = None, False
        tgt = np.asarray(plan["target"], float)                # the s4 start: 5.5 cm over the brick's top
        self._xo_src = tgt[:2].copy()
        self.phase = "XO nav_pick: to its start pose (the Build home), jaws open"
        home = np.asarray(arm.kin.m100_to_ticks(np.r_[XO_HOME_M100, XO_OPEN_M100]), float)
        arm.move(home, 2.5)
        self.phase = f"XO nav_pick: to the X at {np.round(100 * tgt[:2], 1)} cm"
        steps, why, lat = self._xo_run(arm, XO_PROMPTS["nav_pick"], home[5], lambda p: p[2] < tgt[2] - 0.03)
        here = arm.kin.fk_xyz(np.asarray(arm.present(), float))
        err, dz = 1000 * float(np.linalg.norm(here[:2] - tgt[:2])), 1000 * float(here[2] - tgt[2])
        touch = why not in ("settled", f"{XO_MAX_NAV} steps") or err > 1000 * XO_TOUCHUP_PICK or abs(dz) > 25
        self._xo_report("nav_pick", steps, why, lat, err, dz, touch)
        if touch:
            up = np.asarray(plan["high"], float).copy()
            up[5] = arm.cmd[5]
            arm.move(up, 1.0)
            arm.move(plan["start"], 1.0)
            arm.hold_at(plan["start"], tries=2)
        self._xo_pick_done = True

    def _xo_nav_place(self, arm, dst, carry):
        self._xo_dst = dst.copy()
        grip = float(arm.cmd[5])                               # still closed on the brick
        self.phase = f"XO nav_place: to the O at {np.round(100 * dst, 1)} cm"
        steps, why, lat = self._xo_run(arm, XO_PROMPTS["nav_place"], grip, lambda p: p[2] < 0.04)
        here = arm.kin.fk_xyz(np.asarray(arm.present(), float))
        err, dz = 1000 * float(np.linalg.norm(here[:2] - dst)), 1000 * float(here[2] - carry)
        touch = why not in ("settled", f"{XO_MAX_NAV} steps") or err > 1000 * XO_TOUCHUP_PLACE
        self._xo_report("nav_place", steps, why, lat, err, dz, touch)
        if touch:                                              # up first, then over the drop spot (the script's IK)
            if self._xo_ik is None:
                self._xo_ik = self.iks.IK(arm.kin)
            q = arm.cmd.copy()
            for pnt in (np.r_[here[:2], max(carry, here[2])], np.r_[dst, carry]):
                nq, _ = self._xo_ik.solve(pnt, None, q, vertical=0.008)
                nq[5] = grip
                arm.move(nq, 1.2)
                q = nq

    def _lower(self, acts):
        """Grasp deeper: per action below RES_Z_ON, one damped least-squares step on the script's arm model moves the
        gripper frame down by grasp_lower * w(z) (w as the residual's); xy, tool direction (first order), gripper as
        the policy asked."""
        import mujoco as mj
        kin = self.arm.kin
        if self._res_ik is None:
            self._res_ik = self.iks.IK(kin)
        ik = self._res_ik
        idx = ik.vidx[:5]
        jp, jr = np.zeros((3, ik.m.nv)), np.zeros((3, ik.m.nv))
        n = 0
        for i, a in enumerate(acts):
            t = kin.m100_to_ticks(a)
            p, _ = ik.pose(t)
            w = float(np.clip((self.RES_Z_ON - p[2]) / (self.RES_Z_ON - self.RES_Z_FULL), 0.0, 1.0))
            if w <= 0:
                continue
            # never below GRASP_FLOOR_Z (09:18: commands to -0.76 cm pressed the jaws into the table, measured stayed at
            # -0.45 cm, and the loaded arm then stalled in the lift: 0.8-2.2 cm up, counted as missed)
            dz = max(-self.grasp_lower * w, min(0.0, self.GRASP_FLOOR_Z - p[2]))
            if dz >= -5e-4:
                continue
            dp = np.array([0.0, 0.0, dz])
            mj.mj_jacSite(ik.m, ik.d, jp, jr, ik.site)
            J = jp[:, idx]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), dp)
            t2 = np.asarray(t, float).copy()
            t2[:5] += dq * 4096.0 / (2 * np.pi)
            m2 = np.asarray(kin.ticks_to_m100(t2), float)
            m2[5] = a[5]
            acts[i] = m2
            n += 1
        if n:
            self._print(f"[chain] grasp {1000 * self.grasp_lower:.0f} mm deeper: {n} actions lowered")
        return acts

    TRACK_M, TRACK_FLICKER_M = 0.03, 0.012   # m: a brick keeps its ID across looks within these distances
    TRACK_REACH = 0.46        # m: tracker bricks further from the base are not named or planned
    LIFT_IN = 0.25            # a stalled lift far out pulls the brick this fraction toward the base while lifting
    FALLBACK_S = 10.0         # s: the tracker hands a brick the script does not see to it for at most this long per
                              # task (steady position, never one in a plate); 10:57 B6, an arch by the parked arm,
                              # was never seen by the script's finder without it
    GRASP_FLOOR_Z = -0.003    # m (FK gripper frame): grasp-deeper never commands below this (table contact ~ -0.0045)
    EDGE_OK_MM, EDGE_MAX_TILT = 6.0, 40.0     # an edge start: this close to the target, the tool at most this tilted

    def _plan_start(self, ik, brick, sim, seed_ticks, offset=(0., 0.), shift=(0., 0.), brick_height=None, above=0.06):
        """The script's start above the brick (ik_start.plan_start: tool straight down, jaws across the brick), and
        where that misses by more than 8 mm (near the edge of the reach; the script gives up above 10 mm, owner 09:15:
        "less of a wuss with bricks close to the edge") the same heights again with less weight on a vertical tool,
        then with free jaw rotation: the first start within EDGE_OK_MM with the tool <= EDGE_MAX_TILT is used."""
        kw = {} if brick_height is None else {"brick_height": brick_height}
        plan = self._orig_plan_start(ik, brick, sim, seed_ticks, offset, shift, above=above, **kw)
        if plan["err_mm"] <= 8.0 or not sim:
            return plan
        iks = self.iks
        bh = brick_height if brick_height is not None else iks.BRICK_HEIGHT
        xy = np.asarray(brick["xy"], float) + np.asarray(shift, float) + np.asarray(offset, float)
        yaw = brick["yaw"]
        jaws = [np.array([-np.sin(yaw), np.cos(yaw), 0.])]
        if brick.get("shape") == "2x2":
            jaws.append(np.array([np.cos(yaw), np.sin(yaw), 0.]))
        best = None
        for vertical in (0.05, 0.025, 0.01):
            for jaw_set in (jaws, [None]):
                for z in [bh + iks.SIM_HOVER - d for d in (0.0, 0.01, 0.02, 0.03)]:
                    target = np.r_[xy, z]
                    for jaw in jaw_set:
                        start, info = ik.solve(target, jaw, seed_ticks, vertical=vertical)
                        if info["tilt_deg"] > self.EDGE_MAX_TILT:
                            continue
                        if best is None or info["err_mm"] < best[2]["err_mm"]:
                            best = (target, start, info, vertical, jaw is None)
                    if best is not None and best[2]["err_mm"] <= self.EDGE_OK_MM:
                        break
                if best is not None and best[2]["err_mm"] <= self.EDGE_OK_MM:
                    break
            if best is not None and best[2]["err_mm"] <= self.EDGE_OK_MM:
                break
        if best is None or best[2]["err_mm"] >= plan["err_mm"]:
            return plan
        target, start, info, vertical, free_jaw = best
        for up in (above, 0.045, 0.03, 0.02):
            high, info_high = min((ik.solve(target + [0, 0, up], None, sd, vertical=0.02) for sd in (start, seed_ticks)),
                                  key=lambda r: r[1]["err_mm"])
            if info_high["err_mm"] < 4:
                break
        high[4] = start[4]
        start[5] = high[5] = seed_ticks[5]
        _, R = ik.pose(start)
        self._print(f"[chain] edge of the reach: start {plan['err_mm']:.0f} mm off with the tool down -> "
                    f"{info['err_mm']:.1f} mm with the tool {info['tilt_deg']:.0f} deg tilted"
                    + (", jaws free" if free_jaw else ""))
        return dict(plan, target=target, start=start, high=high, err_mm=info["err_mm"], tilt_deg=info["tilt_deg"],
                    high_err_mm=info_high["err_mm"], high_cm=up * 100, jaw=R[:, 2].copy())

    def _lift_after_release(self, arm, f):
        """Owner 12:57: "force him to go up again after the drop instead of pulling the purple plate all the time".
        After a release main() swings straight back to the loading pose; from a low drop at a far plate's near edge
        that dragged the plate along. First lift straight up (>= 5 cm, to at least 13 cm), then go."""
        if not getattr(self, "_just_released", False) or self.fake or f.f_code.co_name != "main":
            return
        self._just_released = False
        try:
            here = arm.kin.fk_xyz(np.asarray(arm.cmd, float))
            z_now = float(arm.kin.fk_xyz(np.asarray(arm.present(), float))[2])
            if self._xo_ik is None:
                self._xo_ik = self.iks.IK(arm.kin)
            g = arm.cmd[5]
            load = np.asarray(arm.ticks(self.ss.LOAD, float(arm.kin.ticks_to_m100(arm.cmd)[5])), float)
            load_xyz = arm.kin.fk_xyz(load)
            z_hi = max(z_now + 0.05, 0.16, float(load_xyz[2]))
            goal = np.r_[here[:2], z_hi]
            q, info = self._xo_ik.solve(goal, None, arm.cmd, vertical=0.02)
            if info["err_mm"] > 15:                       # out of reach straight up: at least 5 cm, wherever
                q, info = self._xo_ik.solve(np.r_[here[:2], z_now + 0.05], None, arm.cmd, vertical=0.02)
                z_hi = z_now + 0.05
            q[5] = g
            arm.move(q, 0.8)
            # owner 13:20 "the scripted IK from fully away pulls back and turns the gripper down, pulling our boxes":
            # main()'s next move is one joint-space swing to the loading pose; from a far drop the wrist turned the
            # jaws down through the plates. Come back at this height in small IK steps, tool vertical, so that last
            # swing is short and starts above the loading pose.
            n = 0
            for k in (1, 2, 3, 4, 5):
                p = np.r_[here[:2] + (load_xyz[:2] - here[:2]) * k / 5, z_hi]
                nq, inf = self._xo_ik.solve(p, None, q, vertical=0.02)
                if inf["err_mm"] > 15:
                    continue
                nq[5] = g
                arm.move(nq, 0.35)
                q, n = nq, n + 1
            self._print(f"[chain] after the drop: straight up {100 * z_now:.1f} -> {100 * z_hi:.1f} cm, back at that "
                        f"height in {n} steps")
        except (KeyboardInterrupt, _Stop):
            raise
        except Exception:
            log.exception("lift after release")

    def _after_move(self, arm, target, f):
        """The script's lift after a grasp (main(): `up`, 6 cm, 0.8 s) is judged right after the move returns, by the
        MEASURED height (> 2.5 cm = got it). 08:58: a 1x2 held at 9 read 1.5 / 2.1 cm because the loaded arm was still
        on its way; 09:59: a 2x4 31.8 cm out (tool 17 deg tilted) went up ~1 cm and sank back to 2.4 cm (owner: "lifted
        1 cm then bumped into the ground"): far out with a brick the shoulder runs out of torque (60 % limit, owner:
        keep the force low). So: wait for the arm; still low with the jaws on something -> lift while pulling the brick
        LIFT_IN toward the base (less shoulder torque), then push the command past the target; every low lift logs its
        height trace."""
        if self.fake or f.f_code.co_name != "main" or target is not f.f_locals.get("up"):
            return
        g = self.g
        goal = float(arm.kin.fk_xyz(np.asarray(target, float))[2])
        want = min(goal - 0.01, 0.035)
        trace = []

        def z_now():
            z = float(arm.kin.fk_xyz(np.asarray(arm.present(), float))[2])
            trace.append(round(100 * z, 1))
            return z

        def wait(s):
            t0 = time.monotonic()
            while time.monotonic() - t0 < s:
                if z_now() >= want:
                    time.sleep(0.25)              # and still up a moment later (09:59: it rose, then sank back)
                    if z_now() >= want:
                        return True
                time.sleep(0.05)
            return False

        if wait(1.5):
            return
        grip = float(arm.kin.ticks_to_m100(arm.present())[5])
        holding = g.GRIP_HOLDING <= grip <= g.GRIP_ON_BRICK
        how = []
        if holding:
            here = arm.kin.fk_xyz(np.asarray(arm.cmd, float))
            xy = np.asarray(here[:2], float) * (1.0 - self.LIFT_IN)
            if self._xo_ik is None:
                self._xo_ik = self.iks.IK(arm.kin)
            q, info = self._xo_ik.solve(np.r_[xy, 0.06], None, arm.cmd, vertical=0.02)
            if info["err_mm"] < 10:
                q[5] = arm.cmd[5]
                arm.move(q, 1.2)
                how.append(f"lifted while pulling in to {np.round(100 * xy, 1)} cm")
                target = q
                if wait(1.0):
                    self._print(f"[chain] the lift stalled at {trace[0]} cm far out: {how[0]}, now {trace[-1]} cm up "
                                f"(trace {trace[::4]})")
                    return
        cmd = np.asarray(target, float).copy()
        for _ in range(4):
            err = np.asarray(target, float)[:4] - np.asarray(arm.present(), float)[:4]
            cmd[:4] = cmd[:4] + np.clip(err, -60.0, 60.0)
            cmd[5] = arm.cmd[5]
            arm.move(cmd, 0.4)
            if wait(0.4):
                break
        how.append("pushed the command past it")
        self._print(f"[chain] the lift stalled low (gripper {grip:.0f}{', holding' if holding else ''}): "
                    f"{'; '.join(how)}; now {trace[-1]} cm up (trace {trace[::4]})")

    def _arm_xy_busy(self):
        """The gripper's xy while the arm works over the table (from the commanded joints: no bus read from here);
        None while the script waits for a brick (the arm is parked / turned away) or there is no arm."""
        if self.fake or self.arm is None:
            return None
        try:
            p = self.arm.kin.fk_xyz(np.asarray(self.arm.cmd, float))
        except Exception:
            return None
        busy = not self._waiting_for_brick() and self.thread is not None and self.thread.is_alive()
        return p[:2] if busy or p[2] < 0.12 else None      # high at the loading pose while waiting: hides nothing

    DETECT_EVERY_S = 0.33

    def detect_now(self) -> bool:
        """Owner 13:03: "can't we just simply check for bricks every single frame. Stateless, simple, easy?" The world
        came only from the script's own brick search, which runs only while the script waits for a brick (not while it
        grasps, carries, inspects or after a restart until it looked again): the bricks froze. Here the chain runs the
        same finder itself on the newest overhead frame, ~3x a second, whatever the script does."""
        if self.fake or self.view is None or time.time() - getattr(self, "_t_detect", 0.0) < self.DETECT_EVERY_S:
            return False
        pipe = getattr(self.cams, "pipe", None) if self.cams is not None else None
        rgb = pipe.newest() if hasattr(pipe, "newest") else None
        if rgb is None or rgb is getattr(self, "_detect_src", None):
            return False
        if not self._world_lock.acquire(blocking=False):  # the script's own search is updating it right now
            return False
        try:
            self._t_detect, self._detect_src = time.time(), rgb
            t0 = time.perf_counter()
            view = self.view
            try:
                bricks, td, mask = self._orig_find(rgb, view)
            except RuntimeError:                              # the drift check: camera moved too far
                return False
            try:
                bricks = self._rim_phantoms(bricks, view)
            except Exception:
                log.exception("rim phantoms")
            self._frames["top"] = rgb
            self._td = td
            self._update_world(bricks, rgb, view)
            try:
                from src.chain import chipstat
                chipstat.record("brick detector (every frame, chain)", 1000 * (time.perf_counter() - t0), "CPU")
            except Exception:
                pass
            return True
        except Exception:
            log.exception("detect now")
            return False
        finally:
            self._world_lock.release()

    def live_now(self) -> dict:
        """The newest overhead (1280x720) and hand pictures, straight from the camera readers (30 fps), for the page's
        live streams; the script's own grabs come only every 0.3-0.5 s."""
        out = {}
        cams = self.cams
        if cams is None:
            return out
        pipe = getattr(cams, "pipe", None)
        if hasattr(pipe, "newest"):
            top = pipe.newest()
            if top is not None:
                out["top"] = top
        lat = getattr(cams, "latest", None)
        if isinstance(lat, tuple) and lat and lat[0] is not None:
            src, rgb = getattr(self, "_live_hand", (None, None))
            if src is not lat[0]:                             # convert each new hand frame once
                rgb = cv2.cvtColor(lat[0], cv2.COLOR_BGR2RGB)
                self._live_hand = (lat[0], rgb)
            out["wrist"] = rgb
        return out

    def _hand_view(self, colour):
        """The held brick in the hand camera (owner 09:00: "anomaly scoring doesn't look at the first person cam to
        find the last angle"): the face toward the gripper camera, which the side camera never sees. Crop = the
        largest blob of the brick's colour in the lower 3/4 of the picture, square with a margin."""
        from src.perception.station_mask import HUE_OF
        hand = self.cams.grab()[1]                            # RGB, 640x480
        hsv = cv2.cvtColor(hand, cv2.COLOR_RGB2HSV)
        h, w = hand.shape[:2]
        m = (hsv[..., 1] >= 90) & (hsv[..., 2] >= 40)
        if colour in HUE_OF:
            hue = HUE_OF[colour]
            d = np.abs(hsv[..., 0].astype(int) - hue)
            m &= np.minimum(d, 180 - d) <= 12
        m[: h // 4] = False
        n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        if n < 2:
            return None, hand
        i = 1 + int(np.argmax(st[1:, 4]))
        if st[i, 4] < 800:
            return None, hand
        x, y, bw, bh = st[i, :4]
        side = int(max(bw, bh) * 1.25)
        cx, cy = x + bw // 2, y + bh // 2
        x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
        x1, y1 = min(w, x0 + side), min(h, y0 + side)
        return hand[y0:y1, x0:x1].copy(), hand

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
            if "released into the" in line:
                self._just_released = True            # the next move of main() starts with a straight lift
            if "waiting for one brick" in line:
                self._wait_line_t = time.time()
            if "GOT THE BRICK" in line:
                self._stable.drop_near(self._target_xy)       # it is in the hand now, not on the table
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

    PLATE_LOOKALIKE = {"cyan": ("blue",), "green": ("green",), "pink": ("pink", "red")}
    RIM_BAND = 0.025          # m: a blob this close to a plate's rim line, in the plate's colour, is the rim

    def _rim_phantoms(self, bricks, view):
        """10:29: the cyan plate's rim came back as a blue brick "B1" ("lies in G3") and was planned. Blobs of the
        plate's own colour on its rim line (|distance to the centre - radius| < RIM_BAND) are dropped."""
        if not bricks or not self._plate_mem:
            return bricks
        rims = []
        for pl in self._plate_mem.values():
            try:
                pts = pl["hull"].reshape(-1, 2).astype(np.float64)
                poly = view.map.xy(pts) if hasattr(view, "map") else np.array(
                    [view.to_xy(u, v) for u, v in cv2.perspectiveTransform(pts.reshape(-1, 1, 2), view.H_td).reshape(-1, 2)])
                c = poly.mean(0)
                rims.append((pl["colour"], c, float(np.median(np.linalg.norm(poly - c, axis=1)))))
            except Exception:
                continue
        keep = []
        for b in bricks:
            xy = np.asarray(b["xy"], float)
            on_rim = any(b.get("colour") in self.PLATE_LOOKALIKE.get(col, ()) and abs(float(np.hypot(*(xy - c))) - r) < self.RIM_BAND
                         for col, c, r in rims)
            if not on_rim:
                keep.append(b)
        return keep

    def _find_bricks(self, rgb, view, brick_height=None):
        res = self._orig_find(rgb, view, brick_height) if brick_height is not None else self._orig_find(rgb, view)
        bricks, td, mask = res
        try:
            bricks = self._rim_phantoms(bricks, view)
        except Exception:
            log.exception("rim phantoms")
        if view is getattr(self, "view", None) or self.view is None:
            self.view = view
            self._frames["top"] = rgb
            self._td = td
            if (time.time() - self._last_world > STILL_WORLD_S or self.task is None) and self._world_lock.acquire(blocking=False):
                try:
                    try:
                        self.clusters = self._find_clusters(bricks, td, mask, view)
                    except Exception:
                        log.exception("clusters")
                    self._update_world(bricks, rgb, view)
                finally:
                    self._world_lock.release()
        self._check_stop()
        if not self._scanned and not self.fake and self.arm is not None and self.cams is not None:
            self._scanned = True
            try:
                self._set_down_held(view, bricks)
            except (KeyboardInterrupt, _Stop):
                raise
            except Exception:
                log.exception("held brick at the start")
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
        fb = getattr(self, "_fallback", None)
        if fb is not None and fb[0] is not t:
            fb = self._fallback = None
        if self.FALLBACK_S > 0 and not near and not t.get("in_plate") and (fb is None or time.time() - fb[1] < self.FALLBACK_S):
            # owner 09:20 ("why does it sometimes retry and sometimes give up directly"): after a miss the script's
            # finder can lose the brick (pushed into a plate, touching another, under the arm) and the chain gave up
            # after LOST_AFTER_S; the chain's tracker usually still has it: hand that one over, the script retries
            try:
                extra = [b for b in self._tracker_plate_bricks(view, bricks) if b["colour"] == t["colour"]
                         and not b.get("in_plate")         # the script drops bricks inside plates: never accepted
                         and np.hypot(*(np.asarray(b["xy"]) - want)) < 0.06]
                if extra:
                    # 09:42 B25 stuck for minutes: the script takes a brick only when it is found twice 1 s apart within
                    # 5 mm, the tracker's position jitters more, and each sighting reset the lost clock. Hand over one
                    # steady position (kept while the tracker stays within 1.2 cm) and stop after FALLBACK_S.
                    if fb is None:
                        fb = self._fallback = (t, time.time(), dict(extra[0]))
                    held = fb[2]
                    e = extra[0]
                    if np.hypot(*(np.asarray(e["xy"]) - np.asarray(held["xy"]))) > 0.012:
                        held = dict(e)
                        self._fallback = (t, fb[1], held)
                    cand, near = cand + [held], [held]
            except Exception:
                log.exception("tracker fallback")
        # a miss can push the brick: then the nearest one of its colour up to 12 cm away is still the task's brick
        cand = near or [b for b in cand if b["colour"] == t["colour"] and np.hypot(*(np.asarray(b["xy"]) - want)) < 0.12]
        chosen = sorted(cand, key=lambda b: np.hypot(*(np.asarray(b["xy"]) - want)))[:1]
        if chosen:
            self._target_xy = np.asarray(chosen[0]["xy"], float)   # the grasp residual pulls toward this
            self._seen_t = time.time()
        return chosen, td, mask

    def _set_down_held(self, view, bricks):
        """Owner 09:22: "we should stop forgetting when we have something in our hand". A restart or STOP while the
        jaws hold a brick left it in the gripper at the rest pose and the new run knew nothing of it. At the start the
        gripper is read; holding (the script's GRIP_HOLDING..GRIP_ON_BRICK) -> set the brick down on the free table
        spot in front farthest from the bricks and plates seen, so the sort finds, inspects and sorts it as usual."""
        g, ss, arm = self.g, self.g.ss, self.arm
        g_now = float(arm.kin.ticks_to_m100(arm.present())[5])
        if not (g.GRIP_HOLDING <= g_now <= g.GRIP_ON_BRICK):
            return
        self._load_plate_mem()
        H_td = getattr(view, "H_td", None)
        plates = []
        for pl in self._plate_mem.values():
            pts = pl["hull"].reshape(-1, 2).astype(np.float64)
            poly = view.map.xy(pts) if hasattr(view, "map") else np.array(
                [view.to_xy(u, v) for u, v in cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H_td).reshape(-1, 2)])
            c = poly.mean(0)
            plates.append((c, float(np.median(np.linalg.norm(poly - c, axis=1)))))
        others = [np.asarray(b["xy"], float) for b in bricks]
        ik = self.iks.IK(arm.kin)
        best = None
        for x in np.arange(0.18, 0.31, 0.02):
            for y in np.arange(-0.12, 0.121, 0.02):
                p = np.array([x, y])
                d = min([np.hypot(*(p - o)) for o in others] + [np.hypot(*(p - c)) - r for c, r in plates] + [1.0])
                if best is None or d > best[0]:
                    q, info = ik.solve(np.r_[p, 0.06], None, arm.cmd, vertical=0.05)
                    if info["err_mm"] < 6:
                        best = (d, p)
        if best is None:
            self._print("[chain] the gripper holds a brick from before, but no free spot to set it down was found")
            return
        p = best[1]
        self._print(f"[chain] the gripper still holds a brick (gripper {g_now:.0f}): setting it down at "
                    f"{np.round(100 * p, 1)} cm ({100 * best[0]:.0f} cm from anything seen), then sorting it as usual")
        grip = float(arm.cmd[5])
        arm.move(np.append(np.asarray(arm.ticks(ss.LOAD, ss.GRIP_OPEN), float)[:5], grip), 2.0)
        q = arm.cmd.copy()
        for z, secs in ((0.08, 1.5), (0.035, 1.0), (0.015, 0.8)):
            nq, _ = ik.solve(np.r_[p, z], None, q, vertical=0.05)
            nq[5] = grip
            arm.move(nq, secs)
            q = nq
        time.sleep(0.3)
        opened = q.copy()
        opened[5] = np.asarray(arm.ticks(ss.LOAD, ss.GRIP_OPEN), float)[5]
        arm.move(opened, 0.6)
        time.sleep(0.3)
        up, _ = ik.solve(np.r_[p, 0.08], None, opened, vertical=0.05)
        up[5] = opened[5]
        arm.move(up, 1.0)
        arm.move(np.asarray(arm.ticks(ss.LOAD, ss.GRIP_OPEN), float), 1.5)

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
            if np.hypot(*xy) > self.TRACK_REACH or abs(xy[1]) > 0.32:
                continue                                  # beyond the arm's reach (10:20: bricks at 65-69 cm were named
                                                          # B1-B3 and planned, again and again)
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
        stable = self._stable.update(list(zip(list(bricks) + in_plates, sizes)), time.time(), self._arm_xy_busy())
        for b, size in stable:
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
            nb = max([int(x[1:]) for x in old_b.values()] + [self._nb_max])   # never hand out a dropped brick's B# again
            now_names, taken = {x.source_id for x in fresh.bricks}, set()
            # brickd 12-06: a brick the script renamed (its colour flickered red/orange, it shifted a little) keeps its
            # B#: a new name takes the ID of a brick that vanished within 3 cm of it in this look
            vanished = sorted((b for b in self.ids.bricks if b.source_id is not None and b.source_id not in now_names),
                              key=lambda o: not o.visible)       # one seen in the last look first, then hidden ones
            # Owner 11:06 "we should continuously track": IDs followed the script's blob names, which change when a
            # blob looks a little different, so B1 / B5 became B8 / B11 between two looks and the rest of a chain named
            # bricks that "no longer existed". Now each look is matched to the last one by position: same colour
            # within TRACK_M (nearest pairs first), then any colour within TRACK_FLICKER_M (red/orange flicker); a
            # brick the chain just dropped keeps its ID where it lands; only what is left gets a new B#.
            arrivals = [a for a in getattr(self, "_arrivals", []) if time.time() - a[4] < 120]
            old_list = list(self.ids.bricks)
            dist = lambda o, b: float(np.hypot(*(np.asarray(o.xyz[:2]) - np.asarray(b.xyz[:2]))))
            used_o, done_b = set(), set()
            for same, lim in ((True, self.TRACK_M), (False, self.TRACK_FLICKER_M)):
                cands = sorted((dist(o, b), oi, bi) for oi, o in enumerate(old_list) for bi, b in enumerate(fresh.bricks)
                               if (o.color == b.color or not same) and dist(o, b) < lim)
                for d, oi, bi in cands:
                    if oi in used_o or bi in done_b:
                        continue
                    fresh.bricks[bi].id = old_list[oi].id
                    used_o.add(oi)
                    done_b.add(bi)
            for bi, b in enumerate(fresh.bricks):
                if bi in done_b:
                    continue
                arr = next((a for a in arrivals if a[1] == b.color
                            and float(np.hypot(*(np.asarray(b.xyz[:2]) - a[2]))) < a[3]), None)
                if arr is not None and arr[0] not in {fresh.bricks[j].id for j in done_b}:
                    b.id = arr[0]                                  # the brick the chain just put here
                    arrivals.remove(arr)
                    self._arrivals = [a for a in self._arrivals if a is not arr]
                    used_o |= {oi for oi, o in enumerate(old_list) if o.id == arr[0]}
                    self._ghost_t.pop(arr[5], None)
                else:
                    nb += 1
                    b.id = f"B{nb}"
                done_b.add(bi)
            taken = {old_list[oi].source_id for oi in used_o}
            vanished = [o for oi, o in enumerate(old_list) if oi not in used_o]
            self._nb_max = nb
            # owner 13:25 "why do we sort so much to crosses": a plate missing from one look let the next look number
            # the plates afresh, and the cyan plate got G1 = the pink plate's ID; "blue" (circle/defect) went to pink.
            # Each plate (by colour name) keeps its G# for the whole run; a new plate gets an unused one.
            gmap = self.__dict__.setdefault("_goal_ids", {})
            gmap.update({k: v for k, v in old_g.items() if k not in gmap and v not in gmap.values()})
            gid = {}
            for g in fresh.goals:
                if g.source_id not in gmap:
                    used = set(gmap.values())
                    gmap[g.source_id] = next(f"G{k}" for k in range(1, 100) if f"G{k}" not in used)
                gid[g.id] = gmap[g.source_id]
            for g in fresh.goals:
                g.id = gid[g.id]
            for b in fresh.bricks:
                if b.in_goal:
                    b.in_goal = gid.get(b.in_goal, b.in_goal)
            # a brick out of sight stays (hidden: under the arm, in the gripper) for GHOST_S, then it is dropped, so
            # old IDs do not pile up as "hidden/buried" bricks the planner reasons about
            t_now = time.time()
            gone = [b for b in self.ids.bricks if b.source_id not in now_names and b.source_id not in taken
                    and t_now - self._ghost_t.setdefault(b.source_id, t_now) < GHOST_S]
            for sid in [k for k in self._ghost_t if k in now_names]:
                self._ghost_t.pop(sid, None)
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
            note = (getattr(self, "goal_notes", None) or {}).get(g.id)
            if note:                                          # owner 12:36: which classes go to which box (defect sort)
                cv2.putText(img, note, (int(u - fs(30)), int(v + fs(30))), cv2.FONT_HERSHEY_SIMPLEX, fs(0.6), (0, 0, 0), int(fs(4)))
                cv2.putText(img, note, (int(u - fs(30)), int(v + fs(30))), cv2.FONT_HERSHEY_SIMPLEX, fs(0.6), (255, 255, 255), int(fs(2)))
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
            # the live camera (30 fps reader), not the script's last grab: when the script idles or was stopped its
            # picture never changes and the tracker kept bricks that were long gone (owner 10:20: "I took them away
            # and it STILL doesn't recognise they're gone", "brick tracking gets stale super fast")
            pipe = getattr(self.cams, "pipe", None) if self.cams is not None else None
            top = pipe.newest() if hasattr(pipe, "newest") else None
            if top is None:
                top = self._frames.get("top")
            if top is not None:
                try:
                    fresh = time.time() - getattr(self, "_hi_t", 0.0) < 3.0
                    hi = getattr(self, "_top_hi", None) if fresh else None
                    dep = getattr(self, "_depth", None) if fresh else None
                    t_f = time.perf_counter()
                    self._frames["fits"] = self._fits.update(top, hires=hi, depth=dep)
                    from src.chain import chipstat
                    det = getattr(getattr(self._fits, "per", None), "detector", None)
                    chipstat.record("3D tracker (box fits, depth, textures)",
                                    max(0.0, 1000 * (time.perf_counter() - t_f) - float(getattr(det, "last_ms", 0) or 0)), "CPU")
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
        q = self._twin_joints()
        if q is not None:
            w["joints"] = q                                      # the brickd console's twin moves the arm with these
        ids = self.ids
        if ids is not None and w.get("bricks"):                  # the planner's IDs (B#) as the twin's brick labels
            by = {x.source_id: x.id for x in ids.bricks}
            w["bricks"] = [{**b, "label": by.get(b.get("name"))} for b in w["bricks"]]
        return w

    def _start_twin_feed(self):
        """About 10 times a second, while the arm moves, the world with the new joints goes to the page: the views
        are refreshed only every 0.25 s while the script waits, and not at all during its IK moves. A publish only
        merges the world into the state (no frames, no bus access)."""
        if getattr(self, "_feed", None) is not None:
            return
        chain = getattr(self.on_step, "__self__", None)
        if chain is None or not hasattr(chain, "publish"):
            return

        def run():
            last = None
            while True:
                time.sleep(0.1)
                try:
                    q = self._twin_joints()
                    if q is None:
                        continue
                    v = np.array(list(q.values()))
                    if last is None or np.abs(v - last).max() > 0.003:
                        last = v
                        chain.publish(world=self.world())
                except Exception:
                    log.debug("twin feed", exc_info=True)
        self._feed = threading.Thread(target=run, name="twin-feed", daemon=True)
        self._feed.start()

    def _grip_rad(self, tick: float) -> float:
        """The gripper in the twin's radians, as rig_real.twin_q: the 14:12 recalibration moved its zero, so the
        raw count goes through the training calibration (01:52); closed on a 2x2 ~0.36 rad, closed empty ~0."""
        if getattr(self, "_gripconv", None) is None:
            try:
                from src.chain.follower import Calibration, Units
                from src.sim.real_align import rad_from_m100
                old = Path(__file__).resolve().parents[2] / "configs/calibration/follower_arm_2026-12-05.json"
                cn, co = Calibration.load(self.arm.a.calib), Calibration.load(old)
                u = Units(cn, co)
                self._gripconv = lambda t: float(rad_from_m100(u.to_policy(cn.m100_from_ticks(np.r_[np.full(5, 2047.0), t])), old)[5])
            except Exception:
                log.exception("twin gripper conversion; raw ticks used")
                self._gripconv = lambda t: float(np.deg2rad((t - 2047.0) * 360.0 / 4096.0))
        return self._gripconv(tick)

    def _twin_joints(self) -> dict | None:
        """The arm's joints for the twin, in the simulator's radians (tick 2047 = zero, as SafetyKinematics.fk_xyz):
        the script's last command (arm.cmd, set with every step it sends), the gripper from its last reading when fresh
        (a held brick stops the jaws short of the command). No bus access here: the script owns the port."""
        arm = self.arm
        cmd = getattr(arm, "cmd", None) if arm is not None else None
        if cmd is None:
            return None
        t = np.asarray(cmd, float).copy()
        p = getattr(self, "_present", None)
        if p is not None and time.time() - p[1] < 1.0:
            t[5] = p[0][5]
        q = np.deg2rad((t - 2047.0) * 360.0 / 4096.0)
        q[5] = self._grip_rad(t[5])
        names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
        return {n: round(float(v), 4) for n, v in zip(names, q)}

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
            self.estop = False                            # a new task after an e-stop: the operator chose to go on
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
            # owner 12:58 "why did it get stuck": after a miss B31 lay against the cyan plate; the script drops every brick
            # inside a plate's outline from its search, the chain still saw it (so the lost clock never ran) -> 150 s.
            if (lost_after and self._waiting_for_brick()
                    and time.time() - max(getattr(self, "_wait_line_t", t0), getattr(self, "_task_t", t0), t0) > WONT_TAKE_S):
                raise SortError(f"the sort demo would not take the brick for {WONT_TAKE_S:.0f} s: it lies against or in a "
                                "plate (or is not lying still)")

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
                self._seen_t = self._task_t = time.time()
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

    def _expect_arrival(self, task, ok):
        """The brick just dropped keeps its ID where it lands (10:33: every arranged brick got a new B#): the next
        look gives a new brick of its colour within reach of the drop spot the old ID."""
        if not ok or self.ids is None:
            return
        b = next((x for x in self.ids.bricks if x.id == task.get("brick")), None)
        g = next((x for x in self.ids.goals if x.id == task.get("goal")), None)
        dest = task.get("goal_xyz")
        if b is None or dest is None:
            return
        tol = (float(getattr(g, "radius", 0.0)) + 0.02) if g is not None else 0.05
        if not hasattr(self, "_arrivals"):
            self._arrivals = []
        self._arrivals = [a for a in self._arrivals if time.time() - a[4] < 120 and a[0] != b.id]
        self._arrivals.append((b.id, b.color, np.asarray(dest[:2], float), tol, time.time(), b.source_id))

    def place(self, task) -> dict:
        r = self._place(task)
        try:
            self._expect_arrival(task, r.get("ok"))
        except Exception:
            log.exception("arrival")
        return r

    def _place(self, task) -> dict:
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
        views, found, went = [], None, False
        evid = []                                             # (view name, crop RGB, the models' result) per frame

        def score(bgr):
            crop, box, how = sc.side_crop(bgr, colour, sc.SIDE_ROI)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            self._frames["p_inspect"] = rgb
            res = self.inspector.inspect(rgb, None)           # owner 10:08: the training-style mask (crop centre hue),
                                                              # not the known colour ("evaluated much worse")
            m = getattr(self.inspector, "last_mask", None)
            shown = rgb.copy()                                # what the models got: background removed
            if m is not None:
                shown[~m] = (shown[~m] * 0.25).astype(np.uint8)
            x, y, side = box
            big = cv2.resize(bgr, (640, 360))
            cv2.rectangle(big, (x // 2, y // 2), ((x + side) // 2, (y + side) // 2), (0, 0, 255), 2)
            # owner 12:25 / 12:55: the console's inspection card = camera with the crop box + the crop + the crop with
            # the background removed. insp_cam is written LAST: a hand-camera view updates only insp_crop/insp_cut, so
            # the console shows the camera picture only while it is at least as new as the crop
            self._frames["insp_crop"] = rgb
            self._frames["insp_cut"] = shown
            self._frames["inspect"] = self._frames["insp_cam"] = cv2.cvtColor(big, cv2.COLOR_BGR2RGB)
            evid.append((cur[0], shown, res, big, self._evid_extra("side camera", bgr, rgb, m, box, how)))
            self._show_input(f"{brick_id} side · {cur[0]}", shown, res)
            return rgb, res, how
        cur = [""]

        def hit(r):
            mark = r["label"] in ("circle", "cross") and r["mark_p"] >= 0.8
            # owner 13:37 "X normally just get PatchCore general defect": a PatchCore hit ended the inspection before
            # the classifier saw the cross from its side. Only a mark ends it early; PatchCore (>= PC_DECIDE) decides
            # in the report after every view, and only when no mark was seen anywhere.
            return mark
        try:
            try:                                              # the face toward the hand camera, before the station
                self.phase = f"inspecting {brick_id}: hand camera (the face the side camera cannot see)"
                hand_hits = 0
                for _ in range(2):
                    crop, _full = self._hand_view(colour)
                    if crop is None:
                        self._print("[chain] hand camera: the held brick not found in the picture")
                        break
                    cur[0] = "hand camera"
                    res = self.inspector.inspect(crop, None)
                    # owner 12:50 ("put the red brick in green although a view said clearly defect"): PatchCore was
                    # fitted and calibrated on the SIDE camera only; on the hand camera it said "defect" (0.68/0.73)
                    # for a brick all 9 side views called clean. Here only the mark classifier counts.
                    # owner 13:00 ("if a clear view shows a defect with a high chance we should respect it"): the B14
                    # hand view showed a black mark under the brick that only PatchCore caught (0.70/0.73 >= 0.676),
                    # the classifier said clean; both count here (two frames, or one very sure)
                    m = getattr(self.inspector, "last_mask", None)
                    shown = crop.copy()
                    if m is not None and m.shape == shown.shape[:2]:
                        shown[~m] = (shown[~m] * 0.25).astype(np.uint8)
                    self._frames["insp_crop"] = crop                  # hand camera: crop + background removed only
                    self._frames["insp_cut"] = shown                  # (owner 12:55: no full hand frame)
                    evid.append(("hand camera", shown, res, cv2.cvtColor(cv2.resize(_full, (640, 360)), cv2.COLOR_RGB2BGR),
                                 self._evid_extra("hand camera", cv2.cvtColor(_full, cv2.COLOR_RGB2BGR), crop, m, None,
                                                  "largest blob of the brick's colour")))
                    self._show_input(f"{brick_id} hand camera", shown, res)
                    if not views or views[-1][0] != "hand camera":
                        views.append(("hand camera", []))
                    views[-1][1].append(crop)
                    if hit(res):
                        hand_hits += 1
                        sure = res["mark_p"] >= 0.9 or float(res.get("anomaly", 0)) >= PC_SURE
                        # 13:16 B48: frame 1 under defect_min, frame 2 over -> early exit, but the report's median said
                        # clean -> green with no station. Now two hits (or one sure), as the report counts them.
                        found = ("hand camera", res["label"]) if hand_hits >= 2 or sure else found
                self._print(f"[chain] hand camera: {len(views[-1][1]) if views else 0} views scored"
                            + (f", {found[1]} seen" if found else ""))
            except (KeyboardInterrupt, _Stop):
                raise
            except Exception:
                log.exception("hand camera view")
            if found:
                raise _HandFound()
            self.phase = f"inspecting {brick_id} at the station (side camera)"
            went = True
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
        except _HandFound:                                    # a mark on the hand camera's face: no station needed
            pass
        finally:
            if went:                                          # (a mark seen by the hand camera: the arm never left)
                arm.move(np.append(kin.m100_to_ticks(np.r_[sc.STATION, 0])[:5], arm.cmd[5]), 0.8)
                if not (self.xo_nav and not self.fake):       # XO's nav_place starts at the station, as in its data
                    arm.move(load, 1.2)
                    arm.move(hold, 1.2)                       # back where the script paused: its carry starts there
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

    def forget_seen(self):
        """Owner 13:19 "forget all sides we saw from bricks between user prompts": the tracker's face textures and the
        overhead pre-inspection memory start empty for every new instruction."""
        fits = getattr(self, "_fits", None)
        if fits is not None and hasattr(fits, "banks"):
            fits.banks.clear()
        self._pre_faces = {}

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
        if not hasattr(self, "_pre_faces"):
            self._pre_faces = {}
        self._pre_faces[brick_id] = (kind, tex, best)
        if best["mark"] in ("circle", "cross") and best["mark_p"] >= self.PRE_MARK_P:
            t = self._tile(tex, f"overhead {kind} face", f"{best['mark']} {best['mark_p']:.2f} (decided from above)")
            head = np.zeros((40, t.shape[1], 3), np.uint8)
            cv2.putText(head, f"{brick_id}: {best['mark']}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 90, 90), 2, cv2.LINE_AA)
            self._frames["inspect_best"] = np.vstack([head, t])
        self._show_input(f"{brick_id} overhead · {kind} face", tex, {**best, "label": best["mark"] if best["mark_p"] > best["clean_p"] else "clean"})
        rep = {"brick": brick_id, "routine": "overhead faces", "faces": {k: v[1] for k, v in faces.items()},
               "decided_by": "classifier (overhead face textures)"}
        try:                                                  # evidence, as for the station
            import json as _json
            from datetime import datetime
            d = Path.home() / "so101-data/chain_inspections" / f"{datetime.now():%Y-%m-%d}" / f"{datetime.now():%H%M%S}_{brick_id}_overhead"
            d.mkdir(parents=True, exist_ok=True)
            for k, (t, r) in faces.items():
                cv2.imwrite(str(d / f"face_{k}.jpg"), cv2.cvtColor(t, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(d / f"face_{k}.png"), cv2.cvtColor(t, cv2.COLOR_RGB2BGR))      # the exact model input
            hi = getattr(self, "_top_hi", None)                    # the full-res overhead frame the faces came from
            if hi is not None:
                cv2.imwrite(str(d / "overhead_full.png"), cv2.cvtColor(hi, cv2.COLOR_RGB2BGR))
            top = self._frames.get("top")
            if top is not None:
                cv2.imwrite(str(d / "overhead_1280.png"), cv2.cvtColor(top, cv2.COLOR_RGB2BGR))
            dec = best["mark"] in ("circle", "cross") and best["mark_p"] >= self.PRE_MARK_P
            (d / "report.json").write_text(_json.dumps({**rep, "decides": dec, "track": tid,
                                                        "decision_context": self._decision_context(brick_id, None)},
                                                       indent=1, default=str))
            self._index(d, {"kind": "overhead", "brick": brick_id, "decides": dec, "best_face": kind,
                            "label": best["mark"] if dec else None, "mark_p": best["mark_p"]})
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
        for k, item in enumerate(evid):
            view, rgb, res, side = item[:4]
            ex = item[4] if len(item) > 4 else {}
            cv2.imwrite(str(d / f"crop_{k:02d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(d / f"side_{k:02d}.jpg"), side)      # the whole side picture (BGR) with the crop box
            # owner 09:35 "record all input data and decisions for review": the camera frame as taken and the exact
            # crop + mask the models got, lossless
            if ex.get("raw_bgr") is not None:
                cv2.imwrite(str(d / f"raw_{k:02d}.png"), ex["raw_bgr"])
            if ex.get("input_rgb") is not None:
                cv2.imwrite(str(d / f"input_{k:02d}.png"), cv2.cvtColor(ex["input_rgb"], cv2.COLOR_RGB2BGR))
            if ex.get("mask") is not None:
                cv2.imwrite(str(d / f"mask_{k:02d}.png"), ex["mask"].astype(np.uint8) * 255)
            rows.append({"n": k, "view": view, **res, **{kk: vv for kk, vv in ex.items() if kk not in ("raw_bgr", "input_rgb", "mask")}})
            t = cv2.resize(rgb, (200, 200), interpolation=cv2.INTER_AREA)
            t = cv2.copyMakeBorder(t, 0, 58, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            pc = res["anomaly"]
            pc_col = (200, 0, 0) if pc >= th.defect_min else (0, 140, 0) if pc <= th.clean_max else (200, 120, 0)
            mk_col = (200, 0, 0) if res["label"] in ("circle", "cross") else (0, 0, 0)
            for i, (txt, col) in enumerate(((view, (0, 0, 0)), (f"-> {res['label']}", mk_col),
                                            (f"PatchCore {pc:.2f}  cls {res['mark']} {max(res['mark_p'], res['clean_p']):.2f}", pc_col))):
                cv2.putText(t, txt, (4, 216 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            tiles.append(t)
        (d / "frames.json").write_text(_json.dumps(rows, indent=1, default=str))
        try:
            best = self._best_evidence(brick_id, colour, evid, r)
            if best is not None:
                cv2.imwrite(str(d / "best.jpg"), cv2.cvtColor(best, cv2.COLOR_RGB2BGR))
                self._frames["inspect_best"] = best
        except Exception:
            log.exception("best evidence")
        r = {**r, "decision_context": self._decision_context(brick_id, colour)}
        (d / "report.json").write_text(_json.dumps(r, indent=1, default=str))
        self._index(d, {"kind": "inspected", "brick": brick_id, "colour": colour, "label": r.get("label"),
                        "verdict": r.get("verdict"), "score": r.get("score"), "decided_by": r.get("decided_by"),
                        "frames": len(rows), "early_exit": r.get("early_exit")})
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

    def _best_evidence(self, brick_id, colour, evid, r):
        """Owner 09:45: "the evidence panel should show a filtered set of all the best evidence it had". A mark verdict:
        the strongest frames of that mark (up to 3); clean / other: the 2 surest clean views, the frame closest to a
        mark and the one PatchCore liked least. Plus the overhead face of this brick if one was judged. Each tile says
        where it came from and why it is shown."""
        label = str(r.get("label") or r.get("verdict") or "")
        items = [(it[0], it[1], it[2]) for it in evid]
        picks = []
        if label in ("circle", "cross"):
            ms = sorted([x for x in items if x[2].get("label") == label], key=lambda x: -float(x[2].get("mark_p", 0)))
            picks = [(x, f"{label} {float(x[2]['mark_p']):.2f}") for x in ms[:3]]
        else:
            cl = sorted(items, key=lambda x: -float(x[2].get("clean_p", 0)))[:2]
            picks = [(x, f"clean {float(x[2].get('clean_p', 0)):.2f}") for x in cl]
            mk = max(items, key=lambda x: float(x[2].get("mark_p", 0)) if x[2].get("mark") in ("circle", "cross") else -1,
                     default=None)
            if mk is not None and mk not in cl and mk[2].get("mark") in ("circle", "cross"):
                picks.append((mk, f"closest to a mark: {mk[2]['mark']} {float(mk[2]['mark_p']):.2f}"))
            pc = max(items, key=lambda x: float(x[2].get("anomaly", 0)), default=None)
            if pc is not None and all(pc is not p[0] for p in picks):
                picks.append((pc, f"highest PatchCore {float(pc[2].get('anomaly', 0)):.2f}"))
        tiles = []
        for (view, rgb, res), why in picks:
            tiles.append(self._tile(rgb, view, why))
        ov = getattr(self, "_pre_faces", {}).get(brick_id)
        if ov is not None:
            kind, tex, res = ov
            tiles.append(self._tile(tex, f"overhead {kind} face",
                                    f"{res['mark']} {res['mark_p']:.2f}" if res["mark_p"] > res["clean_p"] else f"clean {res['clean_p']:.2f}"))
        if not tiles:
            return None
        grid = np.hstack(tiles) if len(tiles) <= 2 else np.vstack([np.hstack(tiles[i:i + 2] + ([np.zeros_like(tiles[0])] if len(tiles[i:i + 2]) < 2 else []))
                                                                    for i in range(0, len(tiles), 2)])
        head = np.zeros((40, grid.shape[1], 3), np.uint8)
        col = (255, 90, 90) if label in ("circle", "cross", "defect") else (120, 230, 120) if label == "clean" else (255, 200, 60)
        cv2.putText(head, f"{brick_id} ({colour}): {label}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA)
        return np.vstack([head, grid])

    @staticmethod
    def _tile(rgb, where, why, size=240):
        t = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        t = cv2.copyMakeBorder(t, 0, 44, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cv2.putText(t, where[:34], (5, size + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1, cv2.LINE_AA)
        cv2.putText(t, why[:34], (5, size + 37), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return t

    def _show_input(self, title, rgb, res):
        """The page's live 'p_inspect': the picture the models just judged (background dimmed as they got it) with
        their answer written on it (owner 09:37: "live see the evidence the system got")."""
        try:
            tile = cv2.resize(rgb, (320, 320), interpolation=cv2.INTER_AREA)
            tile = cv2.copyMakeBorder(tile, 0, 78, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            mark = res.get("label") in ("circle", "cross")
            col = (255, 80, 80) if mark else (120, 230, 120) if res.get("label") == "clean" else (255, 200, 60)
            th = self.inspector
            pc = float(res.get("anomaly", 0.0))
            pc_line = (f"PatchCore {pc:.2f} (clean <= {getattr(th, 'clean_max', 0):.2f}, defect >= "
                       f"{getattr(th, 'defect_min', 0):.2f}){'' if self.decide != 'yolo' else ', not deciding'}"
                       if "anomaly" in res and not res.get("pc_skipped") else
                       ("PatchCore: not used on the hand camera" if res.get("pc_skipped") else "PatchCore: not run on overhead faces"))
            lines = ((title, (220, 220, 220), 0.5),
                     (f"-> {res.get('label')}   cls {res.get('mark')} {float(res.get('mark_p', 0)):.2f} / clean "
                      f"{float(res.get('clean_p', 0)):.2f}", col, 0.55),
                     (pc_line, (200, 200, 200), 0.42))
            for i, (txt, c, sc) in enumerate(lines):
                cv2.putText(tile, txt, (6, 342 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, sc, c, 1, cv2.LINE_AA)
            self._frames["p_inspect"] = tile
        except Exception:
            log.exception("inspection preview")

    def _evid_extra(self, camera, raw_bgr, input_rgb, mask, box, how) -> dict:
        """What a review needs per frame beyond the models' numbers: the inputs and where the arm was."""
        ex = {"camera": camera, "t": round(time.time(), 3), "clock": time.strftime("%H:%M:%S"), "crop_box": box,
              "crop_how": how, "raw_bgr": None if raw_bgr is None else raw_bgr.copy(),
              "input_rgb": None if input_rgb is None else input_rgb.copy(),
              "mask": None if mask is None or getattr(mask, "shape", None) is None or mask.shape != input_rgb.shape[:2] else mask.copy()}
        try:
            ex["joints_m100"] = np.round(self.arm.kin.ticks_to_m100(self.arm.present()), 2).tolist()
        except Exception:
            pass
        return ex

    def _decision_context(self, brick_id, colour) -> dict:
        """The rule, thresholds and models behind a verdict (report.json), so a review can redo the decision."""
        th = self.inspector
        return {"decide": self.decide,
                "rule": ("yolo+pc (owner 13:00): a circle/cross at mark_p >= 0.8, or PatchCore >= defect_min, confirmed on a "
                         "second frame at the same pose (early exit); the report: a mark in >= 2 frames or one >= 0.9 names "
                         "it; else any view whose PatchCore median >= defect_min -> defect (blue); else clean"
                         if self.decide == "yolo" else
                         "combined: classifier marks as above, or PatchCore >= defect_min -> defect; <= clean_max -> clean; "
                         "between -> uncertain"),
                "patchcore_clean_max": getattr(th, "clean_max", None), "patchcore_defect_min": getattr(th, "defect_min", None),
                "overhead_pre_mark_p": self.PRE_MARK_P, "classifier": str(getattr(th, "cls_path", "")),
                "patchcore": str(getattr(th, "pc_path", "")), "devices": [getattr(th, "cls_device", None), getattr(th, "pc_device", None)],
                "model_label": getattr(th, "label", None), "brick": brick_id, "colour": colour,
                "task": {k: v for k, v in (self.task or {}).items() if k in ("brick", "brick_source", "brick_xyz", "colour", "in_plate")},
                "grasp_policy": ckpt_label(self.checkpoint)}

    @staticmethod
    def _index(d, rec):
        """One line per inspection / decision in the day's index.jsonl (next to the brick folders)."""
        import json as _json
        try:
            with open(Path(d).parent / "index.jsonl", "a") as f:
                f.write(_json.dumps({"t": round(time.time(), 3), "clock": time.strftime("%H:%M:%S"), "dir": Path(d).name,
                                     **rec}, default=str) + "\n")
        except OSError:
            log.exception("inspection index")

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
        if is_xo(self.checkpoint) and "--scripted" not in self.extra:
            return (("sort:xo", "sort demo: XO navigates to the X, grasps, carries to the O and releases (IK only as "
                                f"a touch-up beyond {100 * XO_TOUCHUP_PICK:.0f} / {100 * XO_TOUCHUP_PLACE:.0f} cm)")
                    if self.xo_nav else ("sort:xo-ik", "sort demo: IK start -> XO grasp -> IK carry -> XO release"))
        if "--scripted" in self.extra:
            return "sort:scripted", "sort demo: scripted grasp and release (IK only)"
        if "--release" in self.extra:
            return f"{pid}-release-script", f"sort demo: {lab} grasp, scripted release"
        return pid, f"sort demo: IK start -> {lab} grasp -> IK carry -> {lab} release (+ the script's fallbacks)"

    def _have(self, ckpt: str) -> bool:
        return ckpt == "s4" or (Path(ckpt).expanduser() / "config.json").is_file()

    def policy_options(self):
        opts = []
        for k, (ck, lab) in CHECKPOINTS.items():
            miss = "" if self._have(ck) else f"run {PULL.get(k, 'the pull script')} ({ck} missing)"
            if k == "xo":
                opts += [("sort:xo", "sort demo: XO does more: nav to the X, grasp, nav to the O, release", not miss, miss),
                         ("sort:xo-ik", "sort demo: IK nav, XO grasp + XO release", not miss, miss)]
                continue
            opts += [(f"sort:{k}", f"sort demo: {lab} grasp + {lab} release (script fallbacks)", not miss, miss),
                     (f"sort:{k}-release-script", f"sort demo: {lab} grasp, scripted release", not miss, miss)]
        return opts + [("sort:scripted", "sort demo: scripted grasp and release (IK only)", True, "")]

    def set_policy(self, pid: str) -> str:
        pid = {"sort:release-script": "sort:s4-release-script"}.get(pid, pid)
        name, _, rest = pid.removeprefix("sort:").partition("-")
        if name == "scripted":
            ckpt, extra = self.checkpoint, ["--scripted"]
        elif name == "xo" and rest in ("", "ik"):
            ckpt, extra = CHECKPOINTS[name][0], []
        elif name in CHECKPOINTS and rest in ("", "release-script"):
            ckpt, extra = CHECKPOINTS[name][0], (["--release", "script"] if rest else [])
        else:
            raise SortError(f"unknown policy {pid}")
        if not self._have(ckpt):
            raise SortError(f"no checkpoint at {ckpt}: run {PULL.get(name, 'the pull script')}")
        self.checkpoint, self.extra = ckpt, extra
        self.xo_nav = name == "xo" and rest == ""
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
        if estop:
            self.estop = True                             # no automatic resume after an e-stop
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
