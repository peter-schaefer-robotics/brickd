"""End-to-end sorting in the lab simulation: survey, triage, inspect, grasp, station, check and place.

Survey: with the arm parked, the overhead camera finds bricks and receptacles (two-class detector); the scene
graph turns them into 3D positions, and receptacle colour gives the role (green good, red defect, blue special).
Triage: a brick whose overhead crop already shows a confident defect needs one confirming close view.
Inspection: the gripper hovers 5 cm above each other brick and turns its wrist; the wrist camera sees the face that
points up. After the grasp, the arm holds the brick upright above the inspection station, whose camera looks up at
it from 10 cm; four wrist turns show it the underside and the four side faces.
Routing: circles go to the blue box, every other defect to the red box, and a brick goes to the green box only when
every face was seen without a defect. One view at >= 0.9 or two views at >= 0.8 make a defect; a single weaker
one gets a second look from another angle. Bricks still unsure are rejected.
Checks: about every 250 ms while the brick is held, the jaw opening and the wrist image confirm it is still there.
Above the box the overhead camera confirms the box is there. A failed check triggers a recovery: find and regrasp
the dropped brick, or survey the boxes again. Bricks are dropped on a free spot of the box, just above its rim.
Ledger: every brick released into a box, or seen falling into one, is written down. A brick that fell into a box it
does not belong in (or before its check was done) is picked back out of a low tray; in a bowl it is flagged for a
person, as is a box holding more bricks than the ledger knows of.
"""
import numpy as np
import cv2
import mujoco as mj

from src.perception.detector import Detection
from src.perception.scene_graph import SceneGraph, unproject, xy_gap
from src.sim.ik_teacher import Teacher, min_jerk
from src.sorter import anomaly
from src.sorter.scenes import STATION, STATION_CAMERA
from src.vision.approach import project, remove_jaws, robot_mask
from src.vision.train import Inspector

HOVER = 0.05                 # m between brick top and gripper frame while inspecting (higher is out of reach)
# Where the arm waits while the overhead camera looks: raised over the station side, it hides none of the table
# (the lab's home pose hung over the box on the -y side and hid 7.5 % of the sorting area, bricks in that box too).
SURVEY_POSE = (1.35, -0.95, 0.53, 0.01, 0.0)
ROLLS = (0.0, np.pi / 2, -np.pi / 2, np.pi)   # wrist turns that orbit the wrist camera around the brick
CONF, TRIAGE_CONF, STRONG = 0.8, 0.97, 0.9   # classifier confidence: a defect view, overhead triage, decisive alone
# Who decides: 'anomalib' (PatchCore on every view, the classifier names the mark: src/sorter/anomaly.py) or
# 'classifier' (the classifier's views alone, the earlier rule).
DECIDER = 'anomalib'
# Overhead triage: 'on' sorts a brick the overhead view already calls a defect after one confirming close view; 'shadow'
# only logs that verdict and sends every brick to the station (until its thresholds are measured on the corner camera).
TRIAGE = 'shadow'
GOOD_MEAN, DEFECT_MAX = 0.7, 0.6   # good: mean 'good' over the views, and no single view leaning to a defect
MIN_VIEW = 2500              # px: a station view whose detected brick box is smaller has not seen the brick
RECHECK_TURN = np.radians(20)   # a doubtful station view is repeated with the brick turned this much further
STATION_SPEED = 0.6          # rad/s for the turns at the station
TILT = np.radians(15)        # the last station view tilts the tool this much towards the camera (the underside)
THIN = 0.018                 # m: parts lower than this (plates) skip the station (they slip out of the jaws there)
BASE_CLEAR = 0.08            # m around the robot base axis where no brick can lie (the base housing)
VLA_TRIES = 1                # learned grasps per brick and sorting attempt; after that the scripted grasp takes over
VLA_FALLBACK = True          # False: every grasp attempt is the learned one, no scripted release (the VLA alone)
VLA_RADIUS = 0.06            # m: a learned skill that moves the gripper farther than this from its target is stopped
LOSSES = 2                   # losses of one brick before the sorter gives it up for this round
CHECK_EVERY = 8              # control ticks at 30 Hz between grasp checks (about 250 ms)
CARRY_HEIGHT = 0.14          # m, above bowl rims with a hanging brick
SINGULATE_GAP = 0.015        # m; closer neighbours are pushed apart before the grasp
GRASP_BELOW_TOP = 0.016      # m under the stud tops: deep, so the pads hold more of the shell (12 mm slipped at the station)
GRASP_OFFSETS = (0.0, 0.0, 0.004)   # second try: the other axis; third: 4 mm higher (slopes, curved tops)
PROFILED_GRASP = 'low_tall'  # slopes and curved bricks: 'low_tall' = 7 mm above the table and TALL_SHIFT towards the
                             # tall end; 'centre' = like box bricks (16 mm under the top, at the footprint centre). 16 mm
                             # under the top of a slope is 12.8 mm up, while its low end is only 12.9 mm tall (a curved
                             # 2x2's ~6 mm), so the pads held only the tall half and the brick tipped out at the station.
                             # Single bricks with the station, 15 each: slopes 12 instead of 5 into the box (station losses
                             # 0 instead of 10), curved 2x2 11 vs 10, curved 2x3 13 vs 13 (runs/grasp_station_*)
TALL_SHIFT = 0.003           # m towards the tall end (the profile's centre of mass lies 2-4 mm that way)
JAW_GAP = (0.0177, 0.071)    # m between the jaw pads at gripper angle 0, and m per rad (measured on the model)
NARROW = 0.06                # rad: closed this much further than the brick's measured width allows: an edge or a stud
ON_SIDE = (0.029, 0.028)     # m: taller than an upright brick and narrower than one: a brick lying on a side
SQUARE, PROFILE_RISE = 1.3, 0.006   # square footprint (aspect below this); a top rising this much more one way is a slope
WIDE_OPEN = 0.6              # rad, 55 mm between the jaws: used when both fingers stay clear of neighbours and walls
FIXED_FINGER = (-.026, .0121, .020)    # the fixed finger up to 42 mm above its tip: offset along the jaw axis, thickness, width (m)
MOUNT = (-.013, .042, .065, .0475, .0446)  # the wrist camera mount: jaw-axis offset, thickness, width, sideways offset, height above the tips (m)
SHORT = (0.027, 0.04)        # m: lying on a side with a footprint this long (a 2x2): hold it by its flat end faces
SIDE_WIDTH = 0.026           # m: a brick on its side is held across studs and underside, 24 mm plus the studs
LOW_BOX = 0.035              # m: receptacles with a lower rim (trays, 25 mm) can be picked out of; bowls (50 mm) not
PICK_OUTS = 2                # bricks picked back out of a box per scene, at most
BIN_FOR = {'good': 'bin_good', 'circle': 'bin_structural'}   # every other defect goes to bin_reject
HUES = {'bin_good': 125, 'bin_reject': 0, 'bin_structural': 220}   # receptacle colours (degrees)
HUE_TOL = 30                 # degrees around a receptacle's hue that count as its colour (on the real setup: configs/site.yaml)


class Lost(Exception):
    """The brick left the gripper."""


class BoxMissing(Exception):
    """The target box is not where the survey put it."""


class Arm(Teacher):
    """The lab's IK teacher with hooks that run every few control ticks (grasp watch, video)."""

    def __init__(self, env):
        super().__init__(env)
        self.record, self.ticks, self.hooks = False, 0, []

    def tick(self, q, local=False):
        super().tick(q, local)
        self.ticks += 1
        for every, hook in list(self.hooks):
            if self.ticks % every == 0:
                hook()

    def move_joints(self, q, speed=1.5):
        for a, b in self.joint_route(self.command(), np.asarray(q, float)):
            for s in min_jerk(max(6, int(np.ceil(1.875 * np.max(abs(b - a)[:5]) / speed * self.e.fps)))):
                self.tick(a + s * (b - a))
        self.hold(q, 8)

    def solve(self, xyz, yaw=None, **kw):
        """The teacher's IK; a full solve that ends in a pose where the arm touches itself is tried again with the
        wrist turned half round, which holds the jaws along the same axis (16 cm out, the solver otherwise found only
        the touching one and the brick counted as out of reach)."""
        q, cost = super().solve(xyz, yaw, **kw)
        if yaw is not None and kw.get('iterations', 100) >= 100 and not kw.get('lock_roll') and self.self_collides(q):
            for turn in (np.pi, -np.pi):
                seed = q.copy()
                seed[4] += turn
                if self.e.limits[4][0] < seed[4] < self.e.limits[4][1]:
                    alt, c = super().solve(xyz, yaw, **{**kw, 'seed': seed})
                    if c < .03 and not self.self_collides(alt):
                        return alt, c
        return q, cost

    def reachable(self, xyz, yaw, vertical, tol=.006):
        q, cost = self.solve(xyz, yaw, vertical_weight=vertical)
        return cost < .03 and self.position_error(q, xyz) < tol and not self.self_collides(q)

    def servo(self, xyz, yaw, grip, vertical_weight, tol=.0015, rounds=3):
        """Hold the gripper frame over xy although the joints sag under the arm's weight (at 29 cm reach and 8 cm
        height the gripper hung 6-13 mm too far out): aim past the target by the remaining error and settle, a few
        times. Horizontal only (lower down the sag is smaller, so a height correction from above overshoots: the
        jaws then held a plate 3 mm too high), and only for errors a sag explains (under 15 mm). Returns the aim
        offset that holds it there, to carry on along a line with."""
        xyz = np.asarray(xyz, float)
        aim = xyz.copy()
        for _ in range(rounds):
            err = np.r_[xyz[:2] - self.e.xyz[:2], 0.]
            if not tol < np.linalg.norm(err) < .015:
                break
            aim = aim + err
            q, _ = self.solve(aim, yaw, vertical_weight=vertical_weight, seed=self.command(), lock_roll=yaw is None)
            q[-1] = grip
            self.settle(q, xyz, tol, True, cap=20)
        return aim - xyz

    def follow_line_from(self, start, xyz, yaw, grip, vertical_weight=.10, speed=.2, tolerance=.007):
        """The teacher's follow_line, with the commanded line starting at `start` (a servoed aim) instead of where
        the gripper is: otherwise the arm sags back at the start of the line and swings over during it."""
        e, start, xyz = self.e, np.asarray(start, float), np.asarray(xyz, float)
        duration = max(e.cfg['teacher'].get('min_move_s', .2), 1.875 * float(np.linalg.norm(xyz - start)) / speed)
        q = self.command()
        grip_start = float(q[-1])
        for s in min_jerk(max(1, int(np.ceil(duration * e.fps)))):
            q = self.solve(start + s * (xyz - start), yaw, seed=q, iterations=30, vertical_weight=vertical_weight,
                           max_error=.004, lock_roll=yaw is None)[0]
            q[-1] = grip_start + s * (grip - grip_start)
            self.tick(q, True)
        return self.settle(q, xyz, tolerance, True)

    def solve_tool(self, xyz, forward, roll, seed, w=.3, iters=200):
        """IK for the gripper frame at xyz with the tool axis along `forward` (a 5-joint arm reaches directions in the
        vertical plane through the base), the wrist roll joint fixed at `roll` (None: free)."""
        e, m = self.e, self.e.model
        n = 4 if roll is not None else 5
        d, idx = mj.MjData(m), e.vidx[:n]
        q = np.array(seed, float)
        if roll is not None:
            q[4] = roll
        d.qpos[:] = e.data.qpos
        jp, jr, goal = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.asarray(forward, float) / np.linalg.norm(forward)
        for _ in range(iters):
            d.qpos[e.qidx] = q
            mj.mj_forward(m, d)
            f = d.site_xmat[e.site].reshape(3, 3)[:, 0]
            mj.mj_jacSite(m, d, jp, jr, e.site)
            J = np.vstack([jp[:, idx], w * np.cross(jr[:, idx].T, f).T])
            err = np.r_[xyz - d.site_xpos[e.site], w * (goal - f)]
            q[:n] = np.clip(q[:n] + np.clip(J.T @ np.linalg.solve(J @ J.T + .008 ** 2 * np.eye(6), err), -.1, .1), *e.limits[:n].T)
        return q, float(np.linalg.norm(err[:3]))


class Skill:
    """A learned skill: a LeRobot checkpoint (ACT or SmolVLA) run in closed loop with the lab's PolicyRunner, in
    PyTorch or, with `ir`, as an OpenVINO IR (src/sorter/modal_export.py; 1.2 s per chunk on a CPU instead of 7 s)."""
    COLORS = {'bin_good': 'green', 'bin_reject': 'red', 'bin_structural': 'blue'}

    def __init__(self, checkpoint, prompt, device='cpu', ir=None, ov_device='CPU'):
        from src.control.policy import PolicyRunner
        self.runner = PolicyRunner(str(checkpoint), device=device, ir=str(ir) if ir else None, ov_device=ov_device)
        self.prompt, self.backend = prompt, f'openvino {ov_device}' if ir else f'pytorch {device}'
        self.top = any(k.endswith(('top', 'camera1')) for k in self.runner.cfg.image_features)
        self.stopped = None  # why the last run stopped early (a guard), or None

    def run(self, sorter, done, limit, extra_state=None, prompt=None, guard=None):
        """Execute action chunks until done() or `limit` control ticks; the arm's tick limits every step.
        guard(): a reason to stop at once (the arm left the safe region around the brick), or None."""
        e, ticks, self.stopped = sorter.e, 0, None
        sorter.insp.ms.setdefault('policy', [])  # latency per action chunk, next to the vision models
        self.runner.reset()
        while ticks < limit:
            obs = {'observation.state': np.r_[e.q, extra_state] if extra_state is not None else e.q.copy(),
                   'observation.images.wrist': e.camera('wrist', noise=False)[0]}
            if self.top:
                obs['observation.images.top'] = e.camera('top', noise=False)[0]
            for action in sorter.insp.timed('policy', lambda: self.runner.chunk(obs, prompt or self.prompt)):
                sorter.arm.tick(np.asarray(action, float), True)
                ticks += 1
                if done():
                    return True
                if guard is not None and (why := guard()):
                    self.stopped = why
                    return False
        self.stopped = 'time limit'
        return False


def grasp_height(node):
    """Gripper-frame height (the jaw tips) for a top grasp: 12 mm under the measured top, at least 7 mm above
    the table (the fixed jaw reaches 6 mm past the gripper frame; the lab teacher's plate height). The pads reach
    back from the tips, so a lower grasp holds more of the brick's shell. Slopes and curved bricks with
    PROFILED_GRASP 'low_tall': the lowest height, where their side faces are full height along their whole length."""
    bottom = node['pos_3d'][2] - node['size_3d'][2] / 2 + .007
    if PROFILED_GRASP == 'low_tall' and profiled(node):
        return bottom
    return max(node['top_z'] - GRASP_BELOW_TOP, bottom)


def tall_side(node):
    """+1 or -1: which way along the jaw pads (the node's yaw axis) the measured top is higher (0 if flat). A node
    built from the true pose (src/sorter/demos.py) says so itself ('tall')."""
    if 'tall' in node:
        return node['tall']
    pts = node.get('points')
    if pts is None or len(pts) < 40:
        return 0
    s = (pts[:, :2] - node['pos_3d'][:2]) @ np.array([np.cos(node['yaw']), np.sin(node['yaw'])])
    lo, hi = pts[s < 0, 2], pts[s > 0, 2]
    if len(lo) < 10 or len(hi) < 10:
        return 0
    diff = np.mean(hi) - np.mean(lo)  # the mean: next to the middle both halves reach the full height
    return 0 if abs(diff) < .004 else int(np.sign(diff))


class Sorter:
    def __init__(self, env, insp, log=print, skills=None, station=True):
        """skills: optional learned skills {'grasp': Skill, 'release': Skill} or {'full': Skill}; scripted otherwise.
        station: show every brick not already rejected to the station camera (False: decide from the views above)."""
        self.e, self.insp, self.log, self.arm, self.skills = env, insp, log, Arm(env), skills or {}
        self.station = station
        cfg = env.cfg
        self.open, self.closed, self.grasp_open = cfg['robot']['open'], cfg['robot']['closed'], cfg['teacher']['grasp_open']
        self.bins, self.events, self.nodes = {}, [], []
        self.watch, self.empty, self.phase = None, None, ''
        self.held = (.024, .012)  # height of the held brick, and how far its top is above the gripper frame
        self.on_view = None   # evaluation hook: (camera, world point, view) after every judged view
        self.diagnose = None  # evaluation hook: after a loss, how far the true brick is from the jaws
        self.jaw_trace = []   # gripper angle at each grasp check of the current hold
        self.identify = None  # evaluation hook: world point -> name of the true brick there (for the log)
        self.ledger = []      # bricks released into a box or seen falling into one: dict(box, decision, xy, how)
        self.flags = []       # boxes a person should look into: dict(box, why)
        self.audited, self.picked_out = {}, 0
        self.signal = None     # the last brick's defect signal {label, score, region, mark}
        self.face_views = []   # station views with the faces they show (for a face UI): see anomaly.face_record
        self.current = None    # the brick being sorted
        self.last_crop = None  # (x0, y0, side) of the last judged crop
        self.last_crop_img = None  # and the crop itself, as the models saw it (for a refit: src/sorter/refit.py)
        self.vla_tries = 0  # learned grasps tried on the current brick
        self.instruction = None  # what REASON tells ACT for the current brick (logged)
        self.camera_poses = {}  # fixed camera -> base_from_optical the sorter believes (src/sorter/calibrate.py); else the true one

    def cam(self, name):
        """A fixed camera's image, depth, segmentation, intrinsics and the pose the sorter believes: the calibrated
        one from configs/site_cameras.yaml when set (on the real arm there is no other), else the simulator's."""
        rgb, depth, seg, K, T = self.e.camera(name, noise=False)
        return rgb, depth, seg, K, self.camera_poses.get(name, T)

    def calibrate_gripper(self):
        """Close the empty gripper once: where it stalls is the 'holding nothing' reference."""
        q = self.arm.command()
        q[-1] = self.closed
        self.arm.hold(q, 40)
        self.empty = float(self.e.q[5])
        q[-1] = self.open
        self.arm.hold(q, 15)

    # ------------------------------------------------------------------ perception
    def detect(self, rgb, conf=0.4):
        """(label, confidence, box, mask) for every brick and receptacle."""
        res = self.insp.timed('detect', lambda: self.insp.detector.predict(rgb[..., ::-1].copy(), conf=conf, imgsz=640, device=self.insp.det_device,
                                                                          retina_masks=True, verbose=False)[0])
        if res.masks is None:
            return []
        masks = res.masks.data.cpu().numpy() > .5
        return [(res.names[int(c)], float(s), b, m) for c, s, b, m in
                zip(res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.xyxy.cpu().numpy(), masks)]

    def box_role(self, rgb, mask):
        """Receptacle role by colour: the role hue that most saturated pixels of the mask are near (bricks lying in
        the box, or the arm, do not shift a vote the way they shift a median), if at least a quarter are."""
        if mask.sum() < 20:
            return None
        hsv = cv2.cvtColor(rgb[mask][None].astype(np.uint8), cv2.COLOR_RGB2HSV_FULL)[0].astype(float)
        hue, sat = hsv[:, 0] * 360 / 256, hsv[:, 1]
        votes = {k: np.mean((np.minimum(abs(hue - h), 360 - abs(hue - h)) < HUE_TOL) & (sat > 60)) for k, h in HUES.items()}
        role = max(votes, key=votes.get)
        return role if votes[role] >= .25 else None

    def survey(self, boxes_only=False):
        """Park, look from above: brick nodes (3D) with their overhead crops; receptacles by role. With a brick in the
        gripper (boxes only), the arm parks slowly."""
        park = np.r_[SURVEY_POSE, self.arm.command()[5]]  # a held brick stays held
        self.arm.move_joints(park, speed=.6 if boxes_only else 1.5)
        rgb, depth, seg, K, T = self.cam('top')
        # then back to the lab's home pose, where the IK starts from: from the raised pose it called bricks 16 cm out
        # unreachable
        home = np.r_[self.e.cfg['robot']['home'][:5], park[5]]
        self.arm.move_joints(home, speed=.6 if boxes_only else 1.5)
        # The arm's own pixels (pose and camera are known) are never part of a brick or a box. (Parked in the lab's
        # home pose, it hung over a bowl, whose rim then came out at 13 cm and its centre 3.4 cm off.)
        arm = robot_mask(self.e, seg)
        dets = []
        for label, conf, box, mask in self.detect(rgb):
            mask = mask & ~arm
            role = self.box_role(rgb, mask) if label == 'bin' else 'brick'
            if role:
                dets.append(Detection(role, mask, conf))
        graph = SceneGraph(self.e.cfg['brick']['height_reject'])
        graph.update(dets, depth, K, T)
        # the station camera's housing stands on the table: never a brick to sort; nor is anything within the robot's
        # own base (from the corner camera, round 4 'found' a brick at about (0.05, 0) in nearly every scene, a quarter
        # of all attempts)
        graph.nodes = {k: n for k, n in graph.nodes.items() if np.linalg.norm(n['pos_3d'][:2] - STATION_CAMERA[:2]) > .05
                       and np.linalg.norm(n['pos_3d'][:2]) > BASE_CLEAR}
        for d in dets:
            # The rim is the receptacle's highest ring: the scene graph's top lies 1-2.5 cm lower for bowls, and its
            # centre leans towards the inner walls the camera sees at an angle (up to 14 mm). The rim ring alone
            # gives height, centre, size and yaw.
            if d.label in graph.bins:
                pts = unproject(d.mask, depth, K, T)
                if len(pts) < 30:
                    continue
                rim = float(np.percentile(pts[:, 2], 98))
                ring = pts[pts[:, 2] > rim - .006, :2].astype(np.float32)
                b = graph.bins[d.label]
                b['rim_z'] = max(b['rim_z'], rim)
                if len(ring) >= 30:
                    (cx, cy), (w, h), angle = cv2.minAreaRect(ring)
                    b['pos_3d'] = np.r_[cx, cy, b['pos_3d'][2]]
                    b['size_3d'] = np.r_[w, h, b['size_3d'][2]]
                    b['yaw'] = float(np.deg2rad(angle))
                    b['round'] = bool(max(w, h) < 1.15 * min(w, h))  # a bowl: its outline is the square around it
        self.bins.update(graph.bins)
        if boxes_only:
            return []
        nodes = []
        for n in graph.nodes.values():
            if n.get('in_bin') or inside_box(n, self.bins):
                continue  # bricks in a box come from depth below (the detector misses most of them)
            ys, xs = np.nonzero(n['mask'])
            n['top_box'], n['top_rgb'] = np.array([xs.min(), ys.min(), xs.max(), ys.max()], float), rgb
            n['points'] = unproject(n['mask'], depth, K, T)  # the top surface in 3D, for the grasp axis
            n['in_bin'], n['box'] = False, None
            nodes.append(n)
        nodes += self.box_bricks(rgb, depth, K, T, arm)
        self.nodes = nodes
        return nodes

    def box_bricks(self, rgb, depth, K, T, arm):
        """Bricks lying in the receptacles, from depth alone: the detector was never trained on bricks in a box and
        found none of three. Inside a box's measured outline, less its walls, the points more than 8 mm above its
        floor (the 20th percentile height in there) form blobs, joined across 2 px gaps: at 0.75 px/mm an upside-down
        brick shows only the thin ring of its walls, which broke into pieces. Each blob whose points cover at least
        4 cm² (a 2x2 covers 10, the tube inside an upside-down brick under 2) is a brick, with its footprint and yaw
        from those points (minimum-area rectangle). Strips narrower than 12 mm or longer than 9 cm are the box's own
        wall: from the corner camera the measured outline takes in part of the near wall, whose top looked like a
        148 x 4 mm brick 25 mm above the floor."""
        h, w = depth.shape
        v, u = np.mgrid[:h, :w]
        pts = unproject(np.ones((h, w), bool), depth, K, T)
        valid = np.isfinite(depth) & (depth > 0)
        xyz = np.full((h, w, 3), np.nan)
        xyz[valid] = pts
        out = []
        for role, b in self.bins.items():
            c, s = np.cos(b['yaw']), np.sin(b['yaw'])
            d = np.stack([xyz[..., 0] - b['pos_3d'][0], xyz[..., 1] - b['pos_3d'][1]], -1) @ np.array([[c, -s], [s, c]])
            if b.get('round'):
                inside = np.hypot(d[..., 0], d[..., 1]) < max(b['size_3d'][:2]) / 2 - .008
            else:
                half = b['size_3d'][:2] / 2 - .008
                inside = (abs(d[..., 0]) < half[0]) & (abs(d[..., 1]) < half[1])
            inside &= valid & ~arm
            if inside.sum() < 200:
                continue
            floor = float(np.percentile(xyz[..., 2][inside], 20))
            above = inside & (xyz[..., 2] > floor + .008) & (xyz[..., 2] < b['rim_z'] + .04)
            joined = cv2.dilate(above.astype(np.uint8), np.ones((5, 5), np.uint8))
            count, labels = cv2.connectedComponents(joined, connectivity=8)
            for k in range(1, count):
                mask = (labels == k) & above
                if mask.sum() < 20:
                    continue
                p = xyz[mask]
                (cx, cy), (bw, bh), angle = cv2.minAreaRect(p[:, :2].astype(np.float32))
                if bw * bh < 4e-4 or min(bw, bh) < .012 or max(bw, bh) > .09:
                    continue  # too small, or a strip of the box's own wall: the corner camera sees walls obliquely
                yaw = np.deg2rad(angle) + (0. if bw >= bh else np.pi / 2)
                top = float(np.percentile(p[:, 2], 95))
                ys, xs = np.nonzero(mask)
                out.append({'pos_3d': np.r_[cx, cy, (top + floor) / 2], 'size_3d': np.r_[max(bw, bh), min(bw, bh), top - floor],
                            'yaw': float(yaw), 'top_z': top, 'points': p, 'mask': mask, 'in_bin': True, 'box': role,
                            'top_box': np.array([xs.min(), ys.min(), xs.max(), ys.max()], float), 'top_rgb': rgb})
        return out

    def judge(self, rgb, box):
        """(class, confidence, PatchCore score, class probabilities, anomalous region) for a crop. The region is
        the box (x0, y0, x1, y1) in image pixels of PatchCore's anomalous pixels, when the score is not clean."""
        crop = self.last_crop_img = Inspector.crop(rgb, box)
        probs, score, mask = self.insp.judge_full(crop)
        x0, y0, side = self.last_crop = Inspector.crop_box(rgb, box)
        region = anomaly.region_of(mask, x0, y0, side, mask.shape[0]) if mask is not None and score > anomaly.PC_LOW else None
        return self.insp.names[int(np.argmax(probs))], float(np.max(probs)), score, np.asarray(probs, float), region

    def judge_at(self, camera, point, min_area=0):
        """Judge the brick at a world point in a camera image (the arm painted over), or None. min_area: the
        detected box must be at least this large (px), or the view counts as not having seen the brick."""
        rgb, _, seg, K, T = self.e.camera(camera, noise=False)
        clean = remove_jaws(rgb, robot_mask(self.e, seg))
        uv = project(K, T, point)
        boxes = [b for label, _, b, _ in self.detect(clean, conf=.25) if label == 'brick']
        view = None
        if uv is not None and boxes:
            box = min(boxes, key=lambda b: np.hypot((b[0] + b[2]) / 2 - uv[0], (b[1] + b[3]) / 2 - uv[1]))
            seen = not min_area or ((box[2] - box[0]) * (box[3] - box[1]) >= min_area and box[0] <= uv[0] <= box[2] and box[1] <= uv[1] <= box[3])
            view = self.judge(clean, box) + (camera,) if seen else None
        if self.on_view:
            self.on_view(camera, point, view)
        return view

    def vote(self, views):
        """The brick's verdict over its views. Anomalib decider: see src/sorter/anomaly.py (it also leaves the defect
        signal in self.signal). Classifier decider: one view at >= 0.9, or two views at >= 0.8, make a defect. Good
        needs a mean good probability >= 0.7, no defect view and no view leaning towards a defect. Anything else is
        'unsure' (one more look, or rejected)."""
        decision, signal = anomaly.vote(views, self.insp.names)
        if signal is not None:  # with the classifier deciding (no refit on the real setup) Anomalib's signal is still logged
            self.signal = dict(signal, shadow=DECIDER != 'anomalib')
        if DECIDER == 'anomalib' and decision is not None:  # without station views: the classifier rule
            return decision
        views = [v for v in views if v is not None]
        if not views:
            return 'unsure'
        defects = [v for v in views if v[0] != 'good' and v[1] >= CONF]
        if len(defects) >= 2 or any(v[1] >= STRONG for v in defects):
            mean = np.array([v[3] for v in defects]).mean(axis=0)
            mean[self.insp.names.index('good')] = -1
            order = [self.insp.names[i] for i in np.argsort(-mean)]
            # the blue box needs clear evidence of a circle; a weaker one is still a defect (red box)
            return order[0] if order[0] != 'circle' or mean.max() >= .65 else order[1]
        good = self.insp.names.index('good')
        probs = np.array([v[3] for v in views])
        if not defects and probs[:, good].mean() >= GOOD_MEAN and (1 - probs[:, good]).max() < DEFECT_MAX:
            return 'good'
        return 'unsure'

    def suspect(self, views):
        """Index of the view that leans most towards a defect."""
        if DECIDER == 'anomalib':
            return anomaly.most_anomalous(views, self.insp.names)
        good = self.insp.names.index('good')
        return int(np.argmin([v[3][good] if v is not None else 1. for v in views]))

    # ------------------------------------------------------------------ skills
    def doubtful(self, view):
        """A view worth a second look from a slightly different angle."""
        return anomaly.doubtful(view) if DECIDER == 'anomalib' else view is not None and view[0] != 'good'

    def cleared(self, view):
        """A second look showing that the first was a false alarm of that viewpoint (a glint, a stud edge)."""
        return anomaly.cleared(view) if DECIDER == 'anomalib' else view is not None and view[0] == 'good' and view[1] >= CONF

    def approach(self, node, height, grip, vertical=.1):
        """Above the brick at `height` over its top: first high (clear of the neighbours) when the arm reaches that
        high, then straight down; a direct joint move from the parked pose can sweep the jaws through bricks. At the
        far edge of the table (29 cm) a tool pointing down does not reach that high: there the hover is up to 3 cm
        lower, reached from high above a point further in along a line out and down. (The direct move swept the
        moving jaw through such a brick at 2.5 cm and pushed it 4 cm.)"""
        p, yaw = node['pos_3d'], node['yaw']
        r = max(float(np.linalg.norm(p[:2])), 1e-6)
        goal = next((np.r_[p[:2], node['top_z'] + h] for h in (height, height - .01, height - .02, height - .03)
                     if self.arm.reachable(np.r_[p[:2], node['top_z'] + h], yaw, vertical)), np.r_[p[:2], node['top_z'] + height])
        for clear, inward in ((.10, 0.), (.08, 0.), (.10, .06), (.08, .06), (.065, .06), (.065, .09)):
            above = np.r_[p[:2] * max(r - inward, .05) / r, node['top_z'] + clear]
            if clear > goal[2] - node['top_z'] and self.arm.reachable(above, yaw, .025):
                self.arm.move(above, yaw, grip, vertical_weight=.025)
                return self.arm.follow_line(goal, yaw, grip, vertical_weight=vertical, speed=.2)
        return self.arm.move(goal, yaw, grip, vertical_weight=vertical)

    def inspect(self, node):
        """Orbit the wrist camera around the brick (the face pointing up, the sides only at a grazing angle); when
        unsure, look again at the most suspicious side from closer."""
        self.approach(node, HOVER, self.open)
        base, centre, views = self.arm.command(), np.r_[node['pos_3d'][:2], node['top_z']], []
        for roll in ROLLS:
            q = base.copy()
            q[4] = np.clip(base[4] + roll, *self.e.limits[4])
            self.arm.hold(q, 14)
            views.append(self.judge_at('wrist', centre))
            if self.vote(views) not in ('good', 'unsure'):
                break  # a decided defect ends the inspection early
        decision = self.vote(views)
        if decision == 'unsure':  # look again, 1.5 cm closer, at the side that looked most suspicious
            i = self.suspect(views)
            self.arm.move(np.r_[node['pos_3d'][:2], node['top_z'] + HOVER - .015], node['yaw'], self.open, vertical_weight=.1)
            q = self.arm.command()
            q[4] = np.clip(q[4] + ROLLS[min(i, len(ROLLS) - 1)], *self.e.limits[4])
            self.arm.hold(q, 14)
            again = self.judge_at('wrist', centre)
            if self.cleared(again):
                views[i] = again  # a false alarm of that viewpoint (studs seen at an angle look like rings)
            else:
                views.append(again)
            decision = self.vote(views)
        return decision, views

    def confirm(self, node):
        """Triage: a defect seen from above stands if one close view agrees (two views); otherwise the brick gets
        the full inspection."""
        self.approach(node, HOVER, self.open)
        view = self.judge_at('wrist', np.r_[node['pos_3d'][:2], node['top_z']])
        if confident_defect(view):
            return view[0], [view]
        self.events.append(('triage overruled', node['triage']))
        return self.inspect(node)

    def station_views(self):
        """Hold the brick above the inspection station and look at it with the station camera (10 cm away, 45 degrees
        below, outside the station). Upright, the wrist alone turns it once around: four views, each with the
        underside and one side face head-on (the brick circles 12 mm around the roll axis; the crop follows the
        detector). Then the tool tilts 15 degrees towards the camera, twice (turned 0 and 180 degrees), which shows
        the inside of the hollow underside from both sides; the upright views see it only at a grazing angle. The
        brick never turns sideways (that is where it used to slip). Returns [(view, name)]; a view that did not
        clearly detect the brick is None (not seen)."""
        lo, hi = self.e.limits[4]
        cam = self.e.data.cam_xpos[self.e.model.camera('inspect').id]
        toward = (cam - STATION)[:2] / np.linalg.norm((cam - STATION)[:2])
        # first view: the jaws across the line of sight, so a free face looks at the camera; then 90 degrees each
        q0, _ = self.arm.solve(STATION, float(np.arctan2(toward[1], toward[0])), vertical_weight=.3)
        q0[-1] = self.closed
        self.arm.follow_path([[*self.e.xyz[:2], CARRY_HEIGHT], [*STATION[:2], CARRY_HEIGHT]], None, self.closed,
                             vertical_weight=.008, speed=.2)
        self.arm.move_joints(q0, speed=.6)
        rolls = []
        for k in range(4):
            roll = min((q0[4] + k * np.pi / 2 + j * 2 * np.pi for j in (-1, 0, 1)), key=lambda r: max(lo - r, r - hi, 0))
            rolls.append(float(np.clip(roll, lo, hi)))
        out = [(self.station_view(q0, roll, f'turn {k * 90}'), f'turn {k * 90}') for k, roll in enumerate(rolls)]
        i = self.suspect([v for v, _ in out])
        if self.doubtful(out[i][0]):  # a doubtful side: once more, turned a little further
            again = self.station_view(q0, float(np.clip(rolls[i] + RECHECK_TURN, lo, hi)), out[i][1] + ' again')
            if self.cleared(again) and out[i][0][0] == 'good':
                out[i] = (again, out[i][1] + ' again')  # that angle's false alarm (a glint, a stud edge)
            else:  # a view the classifier called a defect stays: a small mark may show from one angle only
                out.append((again, out[i][1] + ' again'))
        for k in (0, 2):  # tilted towards the camera, from two sides: each wall shades the other half of the cavity
            q, err = self.arm.solve_tool(STATION, np.r_[np.sin(TILT) * toward, -np.cos(TILT)], rolls[k], q0, iters=400)
            if err < .015:  # the tilted pose sits ~7 mm off the station point; the crop follows the detector
                q[-1] = self.closed
                self.arm.move_joints(q, speed=STATION_SPEED)
                self.arm.hold(q, 20)
                out.append((self.look(f'tilted {k * 90}'), f'tilted {k * 90}'))
            else:
                out.append((None, f'tilted {k * 90}'))
        self.arm.move_joints(q0, speed=STATION_SPEED)
        self.arm.follow_line(np.r_[STATION[:2], CARRY_HEIGHT], None, self.closed, vertical_weight=.1, speed=.2)
        return out

    def station_view(self, q0, roll, name=''):
        q = q0.copy()
        q[4] = roll
        self.arm.move_joints(q, speed=STATION_SPEED)
        self.arm.hold(q, 20)  # let the brick stop swinging before the picture
        return self.look(name)

    def look(self, name):
        """Judge the held brick in the station camera and keep a face record of the view (src/sorter/anomaly.py):
        which faces it shows and where, from the arm's pose and the grasp, for a later face UI."""
        self.last_crop = None
        view = self.judge_at('inspect', self.e.xyz, min_area=MIN_VIEW)
        if self.current is not None:
            _, _, _, K, T = self.e.camera('inspect', noise=False)
            site = self.e.site
            faces = anomaly.held_faces(self.e.data.site_xpos[site].copy(), self.e.data.site_xmat[site].reshape(3, 3).copy(),
                                       self.current['size_3d'], self.held)
            cam = self.e.data.cam_xpos[self.e.model.camera('inspect').id].copy()
            record = anomaly.face_record(view, name, faces, cam, K, T, project, self.last_crop if view is not None else None)
            record['brick'] = [round(float(x), 3) for x in self.current['pos_3d'][:2]]
            self.face_views.append(record)
        return view

    def grasp(self, node, offset=0., approach=True):
        """Scripted top grasp from the hover pose (the slot a learned grasp policy takes over). approach=False starts
        from wherever the arm is (demonstration recording)."""
        p = node['pos_3d']
        if 'grasp' in self.skills and (self.vla_tries < VLA_TRIES or not VLA_FALLBACK):  # learned grasp, its demos' start pose
            self.vla_tries += 1
            if hasattr(self.skills['grasp'], 'condition'):  # main's PICK (src/sorter/main_vla.py)
                return self.main_pick(node)
            self.demo_start(node)

            def guard():  # the safe region: near the brick, above the table
                if np.linalg.norm(self.e.xyz[:2] - p[:2]) > VLA_RADIUS:
                    return 'left the brick'
                if self.e.xyz[2] < .004:
                    return 'too low'
                return None
            skill = self.skills['grasp']
            skill.run(self, lambda: self.gripping() and self.e.xyz[2] > p[2] + .045, 150, guard=guard)
            q = self.arm.command()  # close fully: a policy's half-closed command would stop an empty jaw mid-way
            q[-1] = self.closed
            self.close_jaws(q)
            ok = self.holding()
            self.events.append(('vla grasp', 'ok' if ok else f'failed ({skill.stopped or "not holding"})'))
            return ok
        if 'grasp' in self.skills:
            self.events.append(('fallback', 'scripted grasp'))
        if approach:
            self.approach(node, .055, self.grasp_open, vertical=.025)  # the lab teacher's approach weights
        self.held = (node['top_z'] - (node['pos_3d'][2] - node['size_3d'][2] / 2), node['top_z'] - grasp_height(node) - offset)
        # The SO-101 has one fixed and one moving jaw, so the gripper frame is not in the middle of the open jaws:
        # aimed at the brick's centre, the fixed jaw passed 4 mm from it and often landed on its edge. Aim the middle
        # of the jaw opening at the brick instead, and open wider where the fingers stay clear of the neighbours.
        opening, jaw, side = self.grasp_opening(node)
        target = np.r_[p[:2] - window_centre(opening) * jaw, grasp_height(node) + offset]
        if PROFILED_GRASP == 'low_tall' and profiled(node):  # towards the tall, heavy end along the pads
            target[:2] += tall_side(node) * TALL_SHIFT * np.array([np.cos(node['yaw']), np.sin(node['yaw'])])
        # At full stretch the joints sag: stop 3 cm above the grasp point, servo there, come down by the same offset.
        self.arm.follow_line(target + [0, 0, .03], node['yaw'], opening, vertical_weight=.055, speed=.2)
        sag = self.arm.servo(target + [0, 0, .03], node['yaw'], opening, .055)
        self.arm.follow_line_from(target + [0, 0, .03] + sag, target + sag, node['yaw'], opening, vertical_weight=.055,
                                  tolerance=.007 + float(np.linalg.norm(sag)))
        q = self.arm.command()
        q[-1] = self.closed
        self.close_jaws(q)
        self.arm.follow_line(self.e.xyz + [0, 0, .056], None, self.closed, vertical_weight=.012)
        self.close_jaws(self.arm.command())
        return self.holding()

    def main_pick(self, node):
        """main's PICK (src/sorter/main_vla.py) from the parked pose, where its episodes start, until the brick is held
        45 mm up. It starts far from the brick, so only the table stops it early."""
        p, skill = node['pos_3d'], self.skills['grasp']
        self.arm.move_joints(self.e.cfg['robot']['home'])
        skill.condition(self, node=node)
        skill.run(self, lambda: self.gripping() and self.e.xyz[2] > p[2] + .045, 360,
                  guard=lambda: 'too low' if self.e.xyz[2] < .004 else None)
        q = self.arm.command()
        q[-1] = self.closed
        self.close_jaws(q)
        ok = self.holding()
        self.events.append(('main pick', 'ok' if ok else f'failed ({skill.stopped or "not holding"})'))
        return ok

    def main_place(self, role):
        """main's PLACE (src/sorter/main_vla.py) from where the arm is after the station: it carries the brick to the
        circled box itself and lets go. True once the jaws are open above the box."""
        skill, xy = self.skills['release'], self.drop_point(role)
        self.stop_watch()
        skill.condition(self, box=role)
        ok = skill.run(self, lambda: self.e.q[5] > self.grasp_open - .1 and np.linalg.norm(self.e.xyz[:2] - xy) < VLA_RADIUS,
                       360, guard=lambda: 'too low' if self.e.xyz[2] < .004 else None)
        self.events.append(('main place', 'ok' if ok else f'failed ({skill.stopped})'))
        if not ok and VLA_FALLBACK:
            self.events.append(('fallback', 'scripted carry'))
        return ok

    def grasp_opening(self, node):
        """(jaw opening, unit vector towards the moving jaw, unit vector along the fingers' width), with the gripper
        above the brick. Aimed so the brick sits mid-way between the open jaws, both fingers must keep 3 mm from every
        other brick and receptacle in the survey: the wide opening if it fits, else the lab teacher's. If neither
        fits (a brick against a box wall or a neighbour), the jaws turn 90 degrees and close across the brick's other
        side if those fingers fit, as wide as that side needs. With nothing clear, the teacher's opening is tried."""
        R = self.e.data.site_xmat[self.e.site].reshape(3, 3)
        jaw, side = R[:2, 2] / np.linalg.norm(R[:2, 2]), R[:2, 1] / np.linalg.norm(R[:2, 1])
        home = node.get('box') if node.get('in_bin') else None  # picking it out of a tray: that tray's walls count
        others = [n for n in self.nodes if n is not node and (not n['in_bin'] or (home and n.get('box') == home))]
        others += [w for role, b in self.bins.items() for w in (walls(b) if role == home else [b])]
        # the wrist camera mount passes 45 mm above the jaw tips: low enough to hit a bowl's rim
        # (the measured rim lies ~4 mm above the real one: the 98th percentile of its depth points)
        mount_low = grasp_height(node) + MOUNT[4] < max([b['rim_z'] for b in self.bins.values() if b.get('round')], default=0) - .004

        def clear(opening, jaw, side):
            centre = node['pos_3d'][:2] - window_centre(opening) * jaw
            fingers = [finger_box(centre, jaw, side, *FIXED_FINGER), finger_box(centre, jaw, side, *moving_finger(opening))]
            ok = all(gap(f, o) >= (.001 if 'rim_z' in o else .003) for f in fingers for o in others)
            if ok and mount_low:
                mount = finger_box(centre, jaw, side, *MOUNT[:4])
                ok = all(gap(mount, b) >= .001 for b in self.bins.values() if b.get('round'))
            return ok

        # Either way round: the wrist turned half round puts the fixed jaw and the camera mount on the other side
        # (the roll joint's range allows that from most angles).
        q = self.arm.command()
        flips = [0.] + [f for f in (np.pi, -np.pi) if self.e.limits[4][0] + .4 < q[4] + f < self.e.limits[4][1] - .4][:1]
        for opening in (WIDE_OPEN, self.grasp_open):
            for f in flips:
                if clear(opening, -jaw if f else jaw, -side if f else side):
                    if f:
                        self.events.append(('grasp flipped', 'the wrist turned half round for room'))
                        self.arm.move_joints(np.r_[q[:4], q[4] + f, q[5]], speed=2.)
                        R = self.e.data.site_xmat[self.e.site].reshape(3, 3)
                        jaw, side = R[:2, 2] / np.linalg.norm(R[:2, 2]), R[:2, 1] / np.linalg.norm(R[:2, 1])
                    return opening, jaw, side
        # the other side of the brick: the jaws then close along the former finger width (either jaw may end up on
        # either side after the wrist turns, so both placements must fit)
        opening = min(jaw_angle(max(node['size_3d'][:2])) + .25, self.open)
        # Only box bricks: turned, a slope or curved brick (its top rises along one axis) is held on its sloped faces
        # and slipped (6 failed grasps in 20 trials), a plate by its ends.
        thin = node['top_z'] - (node['pos_3d'][2] - node['size_3d'][2] / 2) < THIN
        if not thin and not profiled(node) and all(clear(opening, s * side, -s * jaw) for s in (1, -1)):
            node['yaw'] += np.pi / 2
            node['across'] = max(node['size_3d'][:2])
            self.events.append(('grasp turned', 'the usual side has no room for the fingers'))
            self.approach(node, .055, self.grasp_open, vertical=.025)
            R = self.e.data.site_xmat[self.e.site].reshape(3, 3)
            return opening, R[:2, 2] / np.linalg.norm(R[:2, 2]), R[:2, 1] / np.linalg.norm(R[:2, 1])
        self.events.append(('grasp crowded', 'no opening keeps the fingers clear'))
        return self.grasp_open, jaw, side

    def demo_start(self, node):
        """Where the demonstrations start a learned skill: parked, then 5.5 cm above the brick by the scripted
        approach (high first; the direct move from the parked pose swept the jaws through bricks at the far edge)."""
        self.arm.move_joints(self.e.cfg['robot']['home'])
        self.approach(node, .055, self.grasp_open, vertical=.025)

    def close_jaws(self, q, cap=60):
        """Hold the closing command until the jaw has stopped (on the brick or at its empty stop)."""
        still = 0
        for _ in range(cap):
            self.arm.tick(q, True)
            still = still + 1 if abs(self.e.data.qvel[self.e.vidx[-1]]) < .05 else 0
            if still >= 4:
                return

    def let_go(self, lift=.03):
        """Open the jaws, back off upwards and wait a second for a dropped brick to come to rest."""
        q = self.arm.command()
        q[-1] = self.open
        self.arm.hold(q, 10)
        self.arm.follow_line(self.e.xyz + [0, 0, lift], None, self.open, vertical_weight=.012)
        self.arm.hold(self.arm.command(), 30)

    def holding(self, margin=.06):
        """After a closing command: the jaws stopped on something before their empty stop."""
        empty = self.closed if self.empty is None else self.empty  # calibrate_gripper() at the start of a scene
        return self.e.q[5] > empty + margin

    def gripping(self):
        """For learned skills, whose gripper command varies: the command says shut, yet the jaws stand on something.
        (An open gripper alone would pass holding().)"""
        return self.arm.command()[5] < self.grasp_open - .2 and self.holding()

    def held_reference(self):
        """Where the held brick sits in the wrist image (it moves with the camera): its detected box, or None."""
        rgb, _, seg, K, T = self.e.camera('wrist', noise=False)
        uv = project(K, T, self.e.xyz)
        boxes = [b for label, _, b, _ in self.detect(remove_jaws(rgb, robot_mask(self.e, seg)), conf=.25) if label == 'brick']
        return min(boxes, key=lambda b: np.linalg.norm(box_centre(b) - uv)) if boxes and uv is not None else None

    def start_watch(self):
        """Grasp check every ~250 ms. The jaws must not close onto their empty stop (two checks in a row), and the
        wrist image must keep showing the brick where it was after the grasp. Three image misses in a row while
        the jaws still hold something re-read the image instead of dropping everything (lighting and background
        change on the way); with the jaws narrowing too, the brick is slipping out."""
        state = {'grip': 0, 'image': 0, 'ref': self.held_reference(), 'width': float(self.e.q[5])}

        self.jaw_trace = []

        def check():
            width = float(self.e.q[5])
            self.jaw_trace = (self.jaw_trace + [round(width, 3)])[-8:]
            state['grip'] = 0 if self.holding(margin=.03) else state['grip'] + 1
            if state['grip'] >= 2:
                raise Lost('gripper closed on nothing')
            if state['ref'] is None:
                return
            rgb, _, seg, _, _ = self.e.camera('wrist', noise=False)
            boxes = [b for label, _, b, _ in self.detect(remove_jaws(rgb, robot_mask(self.e, seg)), conf=.25) if label == 'brick']
            seen = any(np.linalg.norm(box_centre(b) - box_centre(state['ref'])) < 100 for b in boxes)
            state['image'] = 0 if seen else state['image'] + 1
            if state['image'] >= 3:
                if width < state['width'] - .1:
                    raise Lost('held brick gone from the wrist image, jaws closing')
                self.events.append(('image check', 'brick not recognised, jaws still hold it'))
                state['image'], state['ref'] = 0, self.held_reference()
        self.watch = (CHECK_EVERY, check)
        self.arm.hooks.append(self.watch)

    def stop_watch(self):
        if self.watch in self.arm.hooks:
            self.arm.hooks.remove(self.watch)
        self.watch = None

    def box_seen(self, role):
        """With the arm above the box: is the box still where the survey measured it? The overhead camera looks at
        the box's measured outline; of its pixels that neither the arm (its pose and the camera are known) nor the
        held brick (a disc around the projected gripper) cover, enough must still have the box's colour. The
        detector is no help here: the arm hides most of the box."""
        rgb, _, seg, K, T = self.cam('top')
        b = self.bins[role]
        c, s_ = np.cos(b['yaw']), np.sin(b['yaw'])
        hx, hy = b['size_3d'][:2] / 2 - .008  # just inside the rim
        bowl = max(hx, hy) < 1.15 * min(hx, hy)
        shape = ([(np.cos(a) * hx, np.sin(a) * hy) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)] if bowl
                 else [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)])
        corners = [project(K, T, np.r_[b['pos_3d'][:2] + np.array([[c, -s_], [s_, c]]) @ [x, y], b['rim_z']]) for x, y in shape]
        if any(p is None for p in corners):
            return False
        outline = np.zeros(rgb.shape[:2], np.uint8)
        cv2.fillPoly(outline, [np.round(corners).astype(np.int32)], 1)
        covered = robot_mask(self.e, seg)
        grip = project(K, T, self.e.xyz)
        if grip is not None:
            ys, xs = np.mgrid[:rgb.shape[0], :rgb.shape[1]]
            covered = covered | (np.hypot(xs - grip[0], ys - grip[1]) < 50)
        visible = (outline > 0) & ~covered
        if visible.sum() < 150:  # almost all of it hidden: nothing to contradict the survey
            return True
        hsv = cv2.cvtColor(rgb[visible][None].astype(np.uint8), cv2.COLOR_RGB2HSV_FULL)[0].astype(float)
        hue, sat = hsv[:, 0] * 360 / 256, hsv[:, 1]
        # a box still in place fills its outline (bricks lying in it excepted); one moved by 10 cm covers ~40 %
        return float(np.mean((np.minimum(abs(hue - HUES[role]), 360 - abs(hue - HUES[role])) < HUE_TOL) & (sat > 60))) >= .6

    def drop_point(self, role):
        """A free spot in the receptacle (as the lab teacher drops): of a 3x3 grid 4 cm inside its outline, the cell
        farthest from the bricks already in it, the centre when it is empty. Bowls keep the cells within a circle."""
        b = self.bins[role]
        centre, half = b['pos_3d'][:2], np.maximum(b['size_3d'][:2] / 2 - .04, 0)
        c, s_ = np.cos(b['yaw']), np.sin(b['yaw'])
        cells = [centre + np.array([[c, -s_], [s_, c]]) @ [x, y] for x in np.linspace(-half[0], half[0], 3) for y in np.linspace(-half[1], half[1], 3)]
        if max(b['size_3d'][:2]) < 1.15 * min(b['size_3d'][:2]):  # round: a bowl
            cells = [p for p in cells if np.linalg.norm(p - centre) <= min(half) + 1e-6]
        inside = [n['pos_3d'][:2] for n in self.nodes if n['in_bin'] and np.linalg.norm(n['pos_3d'][:2] - centre) < max(b['size_3d'][:2]) / 2]
        if not inside:
            return centre
        return max(cells, key=lambda p: (round(min(np.linalg.norm(p - q) for q in inside), 3), -np.linalg.norm(p - centre)))

    def carry(self, role):
        """Transport to the box at carry height, check the box, lower, release, retreat."""
        if hasattr(self.skills.get('release'), 'condition') and (self.main_place(role) or not VLA_FALLBACK):
            return  # main's PLACE carried and let go itself
        spec = self.bins[role]
        xy = self.drop_point(role)
        path = [[*self.e.xyz[:2], CARRY_HEIGHT], [.225, self.e.xyz[1], CARRY_HEIGHT], [*xy, CARRY_HEIGHT]]
        if not self.arm.follow_path(path, None, self.closed, vertical_weight=.008, speed=.2):  # gentle: less slip
            raise BoxMissing('path to the box not reachable')
        if not self.box_seen(role):
            raise BoxMissing(f'{role} not under the gripper')
        if 'release' in self.skills:  # learned release from carry height, as demonstrated
            self.stop_watch()
            skill = self.skills['release']
            ok = skill.run(self, lambda: self.e.q[5] > self.grasp_open - .1 and self.e.xyz[2] > CARRY_HEIGHT - .02, 120,
                           guard=lambda: 'left the box' if np.linalg.norm(self.e.xyz[:2] - xy) > VLA_RADIUS else None)
            self.events.append(('vla release', 'ok' if ok else f'failed ({skill.stopped})'))
            if not ok and VLA_FALLBACK:  # scripted: open where the arm is if still over the box, else over the drop point
                self.events.append(('fallback', 'scripted release'))
                if np.linalg.norm(self.e.xyz[:2] - xy) > .03:
                    self.arm.follow_line([*xy, CARRY_HEIGHT], None, self.closed, vertical_weight=.008)
                q = self.arm.command()
                q[-1] = self.grasp_open
                self.arm.hold(q, 15)
            return
        # lower until the brick's bottom is 12 mm above the rim, then open
        self.arm.follow_line([*xy, spec['rim_z'] + .012 + self.held[0] - self.held[1]], None, self.closed, vertical_weight=.008)
        self.stop_watch()
        q = self.arm.command()
        q[-1] = self.grasp_open
        self.arm.hold(q, 15)
        self.arm.follow_line([*xy, CARRY_HEIGHT], None, self.grasp_open, vertical_weight=.008)

    def find_again(self, near, others, radius, box=None):
        """Survey and return the brick near `near` that is none of the other known bricks (by position), or None.
        box: also look inside this receptacle (a brick being picked back out of it)."""
        free = [n for n in self.survey() if (not n['in_bin'] or (box and n.get('box') == box))
                and all(np.linalg.norm(n['pos_3d'][:2] - o) > .02 for o in others)]
        return nearest(free, near, radius)

    # ------------------------------------------------------------------ what went into which box
    def box_at(self, xy, margin=0.):
        """The receptacle whose measured outline (grown by margin) contains the point, or None."""
        for role, b in self.bins.items():
            c, s = np.cos(b['yaw']), np.sin(b['yaw'])
            d = np.array([[c, s], [-s, c]]) @ (np.asarray(xy)[:2] - b['pos_3d'][:2])
            if np.all(abs(d) < b['size_3d'][:2] / 2 + margin):
                return role
        return None

    def box_contents(self):
        """role -> the bricks the last survey saw inside that receptacle."""
        out = {role: [] for role in self.bins}
        for n in self.nodes:
            if n['in_bin'] and n.get('box') in out:
                out[n['box']].append(n)
        return out

    def low(self, role):
        """A tray the jaws can reach into (25 mm walls); not a bowl (50 mm)."""
        b = self.bins[role]
        return not b.get('round') and b['rim_z'] < LOW_BOX

    def fell_into(self, where, before, decision, final, others):
        """After a loss, with the brick not near the point of loss: the box it fell into. A brick that appeared in a
        box since the survey before the loss is the one. With none seen there, a brick on the table that is none of
        the known ones is it (bounced further away; the next round picks it up); with none of those either, the box
        under the point of loss. Written to the ledger. Returns (the brick to pick back out of a tray it does not
        belong in, or None; the box when it is the one the brick's final verdict sends it to, else None)."""
        new = [(role, n) for role, ns in self.box_contents().items() for n in ns
               if all(np.linalg.norm(n['pos_3d'][:2] - m['pos_3d'][:2]) > .025 for m in before.get(role, []))]
        if new:
            role, n = min(new, key=lambda rn: np.linalg.norm(rn[1]['pos_3d'][:2] - where[:2]))
        elif any(not m['in_bin'] and all(np.linalg.norm(m['pos_3d'][:2] - o) > .02 for o in others) for m in self.nodes):
            self.events.append(('lost', 'bounced further away on the table'))
            return None, None
        else:
            role, n = self.box_at(where, .03), None
        if role is None:
            return None, None
        if n is None:  # a guess, never credited as sorted (a plate credited so lay on the table)
            self.events.append(('fell into', f'{role}? (not seen there)'))
            self.flags.append(dict(box=role, why=f'a brick may have fallen in ({decision}), not seen'))
            return None, None
        belongs = final and BIN_FOR.get(decision, 'bin_reject') == role
        self.events.append(('fell into', role + (' (its box)' if belongs else '')))
        if belongs:
            self.ledger.append(dict(box=role, decision=decision, xy=n['pos_3d'][:2].copy(), how='fell'))
            return None, role
        if self.low(role) and self.picked_out < PICK_OUTS:
            self.picked_out += 1
            self.events.append(('pick out', role))
            return n, None
        self.ledger.append(dict(box=role, decision=decision, xy=n['pos_3d'][:2].copy(), how='fell'))
        self.flags.append(dict(box=role, why=f'a brick fell in ({decision}, {"final" if final else "not yet checked"})'))
        return None, None

    def left_in(self, box):
        """A brick could not be picked back out of a box it does not belong in."""
        if box:
            self.audited[box] = self.audited.get(box, 0) + 1
            self.flags.append(dict(box=box, why='a brick that does not belong there could not be picked back out'))

    def audit(self):
        """Bricks seen in each box against the ledger. More than that got in unnoticed (pushed in by the jaws, a fall
        the checks missed). Returns the surplus bricks in trays (those farthest from where the ledger put bricks)
        to pick back out; the others are flagged."""
        extra = []
        for role, ns in self.box_contents().items():
            known = [entry['xy'] for entry in self.ledger if entry['box'] == role]
            surplus = len(ns) - len(known) - self.audited.get(role, 0)
            if surplus <= 0:
                continue
            for n in sorted(ns, key=lambda n: -min([np.linalg.norm(n['pos_3d'][:2] - k) for k in known], default=1.))[:surplus]:
                self.audited[role] = self.audited.get(role, 0) + 1
                pick = self.low(role) and self.picked_out < PICK_OUTS
                self.events.append(('box audit', f'{role}: a brick more than were put there' + (', picking it out' if pick else '')))
                if pick:
                    self.picked_out += 1
                    n['extra'] = True
                    extra.append(n)
                else:
                    self.flags.append(dict(box=role, why='a brick got in unnoticed'))
        return extra

    # ------------------------------------------------------------------ the loop
    def sort_one(self, node, decision, views=()):
        """Grasp, show the brick to the station camera unless it is already a defect, carry it to its box; recover
        from failed grasps, slips and moved boxes. views: the wrist views of the inspection, voted on again together
        with the station's."""
        if 'full' in self.skills:  # one VLA grasps, carries and releases from the hover pose; box as prompt and state
            role = BIN_FOR.get(decision, 'bin_reject')
            box = np.r_[self.bins[role]['pos_3d'][:2], self.bins[role]['rim_z']]
            held = []
            self.demo_start(node)
            # done once it has held the brick and opened again, back up at carry height
            released = lambda: self.arm.command()[5] > self.grasp_open - .1 and self.e.xyz[2] > CARRY_HEIGHT - .03
            self.skills['full'].run(self, lambda: held.append(self.gripping()) or (any(held) and released()),
                                    450, extra_state=box, prompt=f'put the brick in the {Skill.COLORS[role]} box')
            # placement check: a brick still lying where it was has not been sorted
            still = nearest([n for n in self.survey() if not n['in_bin']], node['pos_3d'], .03)
            return decision, role if any(held) and still is None else None
        others = [n['pos_3d'][:2].copy() for n in self.nodes if n is not node]
        if not self.arm.reachable(np.r_[node['pos_3d'][:2], grasp_height(node)], node['yaw'], .055, tol=.012):
            self.events.append(('out of reach', str(np.round(node['pos_3d'][:2], 3))))
            self.left_in(node.get('box') if node.get('in_bin') else None)  # a brick to pick out of a box stays there
            return decision, 'out of reach'
        if max(node['size_3d'][:2]) < SQUARE * min(node['size_3d'][:2]):
            node['yaw'] = profile_yaw(node)  # a slope or curved 2x2: the jaws go on its flat side faces
        across = node['size_3d'][1]  # the jaws close across the narrower side of the footprint
        if lying_on_side(node):
            across = min(across, SIDE_WIDTH)  # whatever the mask's edge says: the jaws close between the studs
            if SHORT[0] < node['size_3d'][0] < SHORT[1]:
                node['yaw'] += np.pi / 2  # a 2x2 on a side: hold its flat end faces, not the studs against the underside
                across = node['size_3d'][0]
        # A brick already found defective goes straight to its box; every other one is shown to the station. Plates
        # are the exception: the jaws hold only ~3 mm of their shell, and in the station's moves they slipped 51 times
        # in 21 scenes (72 % of all losses), so they keep the verdict from above (logged).
        thin = node['top_z'] - (node['pos_3d'][2] - node['size_3d'][2] / 2) < THIN
        attempt, slips, shown = 0, 0, decision not in ('good', 'unsure') or not self.station or thin
        self.vla_tries = 0
        inbox = node.get('box') if node.get('in_bin') else None  # being picked back out of this box
        if thin and self.station and decision in ('good', 'unsure'):
            self.events.append(('station skipped', 'plate'))
        while attempt < len(GRASP_OFFSETS) and slips < LOSSES:
            tried = node['yaw']
            ok = self.grasp(node, GRASP_OFFSETS[attempt])
            # caught by an edge or a stud, not across the brick: the jaws closed well past the measured width
            narrow = ok and self.e.q[5] < jaw_angle(node.get('across', across)) - NARROW
            if not ok or narrow:
                self.events.append(('narrow grip' if narrow else 'grasp failed', attempt))
                attempt += 1
                self.let_go()
                node = self.find_again(node['pos_3d'][:2], others, .05, inbox)
                if node is None:
                    self.left_in(inbox)
                    return decision, None
                inbox = node.get('box') if node.get('in_bin') else None
                turned = False
                if attempt == 1:  # the second try uses the other grasp axis: the measured yaw can be 90° off
                    off = lambda y: abs((y - tried + np.pi / 2) % np.pi - np.pi / 2)
                    turned = off(node['yaw'] + np.pi / 2) > off(node['yaw'])
                    node['yaw'] += np.pi / 2 if turned else 0.
                across = node['size_3d'][0 if turned else 1]  # the yaw is the long axis: the jaws close across it
                continue
            if inbox:
                self.events.append(('picked out', inbox))
                self.audited[inbox] = max(0, self.audited.get(inbox, 0) - 1)
                inbox = None
            self.start_watch()
            try:
                if not shown:
                    self.phase = 'station'
                    shown, seen = True, self.station_views()
                    decision = self.vote(list(views) + [v for v, _ in seen])
                    if decision == 'good' and any(v is None for v, _ in seen):
                        decision = 'unseen'  # a side the station did not see: not proven good
                    self.events.append(('station', ' '.join(f'{v[0]}:{v[1]:.2f}' if v else '-' for v, _ in seen) + f' -> {decision}'))
                role = BIN_FOR.get(decision, 'bin_reject')
                self.instruction = f'release the brick into the {Skill.COLORS.get(role, role)} box'  # REASON -> ACT
                self.events.append(('instruction', f'{decision}: {self.instruction}'))
                self.phase = 'carry'
                for _ in range(3):
                    try:
                        self.carry(role)
                        self.ledger.append(dict(box=role, decision=decision, xy=self.e.xyz[:2].copy(), how='released'))
                        return decision, role
                    except BoxMissing as exc:  # look again from above, with the brick still in the gripper
                        self.events.append(('box missing', str(exc)))
                        self.survey(boxes_only=True)
                return decision, None
            except Lost as exc:  # step back: open, find the dropped brick and grasp it again
                self.events.append(('lost', f'{exc} ({self.phase})'))
                if self.diagnose:  # evaluation: was it really gone?
                    self.events.append(('lost truth', self.diagnose()))
                self.stop_watch()
                slips += 1
                where, before = self.e.xyz.copy(), self.box_contents()
                self.let_go()
                node = self.find_again(where, others, .15)
                if node is None:  # not on the table: into a box?
                    node, role = self.fell_into(where, before, decision, shown, others)
                    if node is None:
                        return decision, role
                    inbox = node['box']
            finally:
                self.stop_watch()
        self.left_in(inbox)
        return decision, None

    def singulate(self, node, gt_bricks):
        """Push the brick away from its too-close neighbours with the lab teacher's singulation skill."""
        brick = min(gt_bricks, key=lambda b: np.linalg.norm(self.e.brick_position(b.name)[:2] - node['pos_3d'][:2]))
        self.arm.obs = self.e.observe()
        try:
            ok = self.arm.run(self.arm.obs, record=False, task=1, brick=brick).success
        except ValueError:  # the teacher refuses bricks it does not count as exposed (e.g. leaning on another)
            ok = False
        self.events.append(('singulated' if ok else 'singulation failed', brick.name))

    def triage(self, nodes):
        """Bricks left on the table, with an overhead verdict for the obvious defects."""
        nodes = [n for n in nodes if not n['in_bin']]
        for n in nodes:
            cls, conf = self.judge(n['top_rgb'], n['top_box'])[:2]
            n['triage_seen'] = cls if cls != 'good' and conf >= TRIAGE_CONF else None  # logged in every mode
            n['triage'] = n['triage_seen'] if TRIAGE == 'on' else None
        return nodes

    def run(self, gt_bricks, max_cycles=20):
        """Sort until no brick is left on the table: obvious defects first, then free bricks before crowded ones
        (picking the free ones often frees the rest); a crowded brick is pushed apart once."""
        log = []
        self.calibrate_gripper()
        nodes = self.triage(self.survey())
        nodes = self.audit() + nodes
        cycles, failures, pushed = 0, {}, set()
        while nodes and cycles < max_cycles:
            cycles += 1
            crowded = {id(n): not n['in_bin'] and any(xy_gap(n, o) < SINGULATE_GAP for o in nodes if o is not n) for n in nodes}
            node = min(nodes, key=lambda n: (not n.get('extra'), n.get('triage') is None, crowded[id(n)], np.linalg.norm(n['pos_3d'][:2])))
            key = tuple(np.round(node['pos_3d'][:2] / .02).astype(int))  # 2 cm cells: the same brick again
            if failures.get(key, 0) >= 2:
                self.events.append(('skipped', str(key)))
                nodes = [n for n in nodes if n is not node]
                continue
            if crowded[id(node)] and key not in pushed and len(pushed) < len(gt_bricks):
                pushed.add(key)  # once per place; still crowded afterwards: grasp it anyway
                self.singulate(node, gt_bricks)
                nodes = self.triage(self.survey())
                continue
            t0, first_event = self.e.data.time, len(self.events)
            who = self.identify(node['pos_3d']) if self.identify else None
            self.current, self.signal, faces_before, self.instruction = node, None, len(self.face_views), None
            if node.get('triage'):  # one close view confirms an overhead verdict, or the full inspection follows
                decision, views = self.confirm(node)
            else:
                decision, views = self.inspect(node)  # still unsure after the extra view: rejected, to be safe
            final, role = self.sort_one(node, decision, views)
            if role == 'out of reach':
                role, failures[key] = None, 2
            elif role is None:
                failures[key] = failures.get(key, 0) + 1
            log.append(dict(pos=np.round(node['pos_3d'], 3).tolist(), brick=who, triage=node.get('triage'),
                            triage_seen=node.get('triage_seen'), signal=self.signal, faces=self.face_views[faces_before:],
                            views=[v[:2] if v else None for v in views], decision=final, box=role, instruction=self.instruction,
                            skills={k: sum(e[0] == k and str(e[1]).startswith('ok') for e in self.events[first_event:])
                                    for k in ('vla grasp', 'vla release', 'main pick', 'main place')},
                            fallbacks=sum(e[0] == 'fallback' for e in self.events[first_event:]),
                            slips=sum(e[0] == 'lost' for e in self.events[first_event:]), seconds=round(float(self.e.data.time - t0), 1)))
            self.log(f"  brick at {np.round(node['pos_3d'][:2], 3)}: {final} -> {role} ({log[-1]['seconds']} s)")
            nodes = self.triage(self.survey())
            nodes = self.audit() + nodes
        return log


def confident_defect(view):
    return view is not None and view[0] != 'good' and view[1] >= CONF


def top_profile(node, yaw):
    """How much the measured top height changes along the direction yaw across the brick (m): the 90th percentile
    height in six bins along it, their range. Studs give a few mm, slopes and curves 2-3 cm."""
    pts = node.get('points')
    if pts is None or len(pts) < 40:
        return 0.
    s = (pts[:, :2] - node['pos_3d'][:2]) @ np.array([np.cos(yaw), np.sin(yaw)])
    edges = np.linspace(np.percentile(s, 3), np.percentile(s, 97), 7)
    k = np.digitize(s, edges)
    tops = [np.percentile(pts[k == i, 2], 90) for i in range(1, len(edges)) if (k == i).sum() >= 5]
    return float(np.ptp(tops)) if len(tops) >= 3 else 0.


def profiled(node):
    """A slope or a curved brick: its top rises by more than 12 mm along one of its axes (box bricks: studs only).
    A node built from the true pose (src/sorter/demos.py) says so itself ('profiled')."""
    if 'profiled' in node:
        return node['profiled']
    return max(top_profile(node, node['yaw']), top_profile(node, node['yaw'] + np.pi / 2)) > .012


def profile_yaw(node):
    """For a square footprint: which way the jaws close. A slope or curved brick is a profile extruded sideways; its
    flat extruded faces are where the jaws hold, and along the profile the top height changes by 2-3 cm, across it
    only by the studs (5 mm). The yaw (the axis the jaws close across) is the one along which the measured top height
    changes most. The overhead scene graph often picks the wrong one of the two (its slope test misses many), and
    jaws closing on the sloped face slip off. Box bricks are flat both ways and keep their yaw."""
    pts = node.get('points')
    if pts is None or len(pts) < 40:
        return node['yaw']
    spread = []
    for yaw in (node['yaw'], node['yaw'] + np.pi / 2):
        s = (pts[:, :2] - node['pos_3d'][:2]) @ np.array([np.cos(yaw), np.sin(yaw)])
        edges = np.linspace(np.percentile(s, 3), np.percentile(s, 97), 7)
        k = np.digitize(s, edges)
        tops = [np.percentile(pts[k == i, 2], 90) for i in range(1, len(edges)) if (k == i).sum() >= 5]
        spread.append(np.ptp(tops) if len(tops) >= 3 else 0.)
    return node['yaw'] + np.pi / 2 if spread[1] > spread[0] + PROFILE_RISE else node['yaw']


def window_centre(opening):
    """Where the middle of the open jaws lies from the gripper frame, along the jaw axis (m; measured on the model,
    near the tips: the fixed jaw's face stays at -19.9 mm, the moving one opens from -0.1 to +54 mm)."""
    return float(np.interp(opening, [0, .17, .45, .6, .85], [-.012, -.0058, .003, .0074, .0171]))


def moving_finger(opening):
    """(offset of the moving finger's middle along the jaw axis, its thickness, its width) for this opening: from its
    inner face to its outer side up to 42 mm above the tip, 11-13 mm (measured on the model's meshes)."""
    face = float(np.interp(opening, [0, .17, .45, .6, .85], [-.0001, .0083, .0259, .0347, .0542]))
    return face + .006, .012, .020


def finger_box(centre, jaw, side, offset, thick, width, along=0.):
    """A footprint of the gripper (a finger, the camera mount) as a scene-graph node (for xy_gap), the gripper frame
    at `centre`; along: its offset in the fingers' width direction."""
    return {'pos_3d': np.r_[centre + offset * jaw + along * side, 0.], 'size_3d': np.r_[width, thick, 0.],
            'yaw': float(np.arctan2(side[1], side[0]))}


def gap(a, b):
    """Clearance between a gripper footprint and an obstacle; a bowl (b['round']) as the circle it is, not as the
    square outline around it (its corners stick out 2.6 cm)."""
    if not b.get('round'):
        return xy_gap(a, b)
    c, s = np.cos(a['yaw']), np.sin(a['yaw'])
    d = np.array([[c, s], [-s, c]]) @ (b['pos_3d'][:2] - a['pos_3d'][:2])
    return float(np.linalg.norm(np.maximum(abs(d) - a['size_3d'][:2] / 2, 0)) - max(b['size_3d'][:2]) / 2)


def walls(b, thick=.008):
    """A tray's four walls as footprints, along the inside of its measured outline (picking a brick out of it)."""
    c, s = np.cos(b['yaw']), np.sin(b['yaw'])
    ax, ay = np.array([c, s]), np.array([-s, c])
    hx, hy = b['size_3d'][:2] / 2
    return [{'pos_3d': np.r_[b['pos_3d'][:2] + k * (h - thick / 2) * a, 0.], 'size_3d': np.r_[size, 0.], 'yaw': b['yaw']}
            for a, h, size in ((ax, hx, (thick, 2 * hy)), (ay, hy, (2 * hx, thick))) for k in (1, -1)]


def jaw_angle(width):
    """Gripper angle at which the pads touch a brick this wide (less ~0.03 rad: the contact gives a little)."""
    return (width - JAW_GAP[0]) / JAW_GAP[1] - .03


def lying_on_side(node):
    """Taller than an upright brick (23.7 mm) and narrower than one (31.8 mm), or long and narrow (a 2x4 whose mask
    the side face widened to 29 mm): a brick lying on one of its sides. Slopes and curved 2x2s are tall but square."""
    height = node['top_z'] - (node['pos_3d'][2] - node['size_3d'][2] / 2)
    w, l = min(node['size_3d'][:2]), max(node['size_3d'][:2])
    return height > ON_SIDE[0] and (node['size_3d'][1] < ON_SIDE[1] or l > 1.8 * w)


def box_centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def nearest(nodes, point, radius):
    near = [n for n in nodes if np.linalg.norm(n['pos_3d'][:2] - np.asarray(point)[:2]) < radius]
    return min(near, key=lambda n: np.linalg.norm(n['pos_3d'][:2] - np.asarray(point)[:2])) if near else None


def inside_box(node, bins, margin=.012):
    """Inside a receptacle's measured outline (less a margin), in the receptacle's own frame."""
    def inside(b):
        c, s = np.cos(b['yaw']), np.sin(b['yaw'])
        d = np.array([[c, s], [-s, c]]) @ (node['pos_3d'][:2] - b['pos_3d'][:2])
        return np.all(abs(d) < np.maximum(b['size_3d'][:2] / 2 - margin, .015))
    return any(inside(b) for b in bins.values())
