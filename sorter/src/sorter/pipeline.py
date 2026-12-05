"""End-to-end sorting in the lab simulation: survey, triage, inspect, grasp, check and place.

Survey: with the arm parked, the overhead camera finds bricks and receptacles (two-class detector); the scene
graph turns them into 3D positions, and receptacle colour gives the role (green good, red defect, blue special).
Triage: a brick whose overhead crop already shows a confident defect needs only one confirming close view.
Inspection: the gripper hovers 5 cm above each other brick and turns its wrist; the wrist camera sees the top and
the four sides at an angle. After the grasp the arm shows the underside to the second (side) camera.
Routing: circles go to the blue box, every other defect to the red box, and a brick goes to the green box only when
all its faces were seen without a defect. Uncertain bricks get one more, closer view of the most suspicious side,
and are rejected if still unsure.
Checks: about every 250 ms while the brick is held, the jaw opening and the wrist image confirm it is still there.
Above the box the overhead camera confirms the box is there. A failed check triggers a recovery: find and regrasp
the dropped brick, or survey the boxes again. Bricks are dropped on a free spot of the box, just above its rim.
"""
import numpy as np
import cv2
import mujoco as mj

from src.perception.detector import Detection
from src.perception.scene_graph import SceneGraph, unproject, xy_gap
from src.sim.ik_teacher import Teacher, min_jerk
from src.vision.approach import project, remove_jaws, robot_mask
from src.vision.train import Inspector

HOVER = 0.05                 # m between brick top and gripper frame while inspecting (higher is out of reach)
ROLLS = (0.0, np.pi / 2, -np.pi / 2, np.pi)   # wrist turns that orbit the wrist camera around the brick
CONF, TRIAGE_CONF, BOTTOM_CONF = 0.8, 0.97, 0.9   # classifier confidence: close look, overhead triage, side camera
GOOD_MEAN, DEFECT_MAX = 0.7, 0.6   # good: mean 'good' over the views, and no single view leaning to a defect
CHECK_EVERY = 8              # control ticks at 30 Hz between grasp checks (about 250 ms)
CARRY_HEIGHT = 0.14          # m, above bowl rims with a hanging brick
SINGULATE_GAP = 0.015        # m; closer neighbours are pushed apart before the grasp
GRASP_BELOW_TOP = 0.012      # m under the stud tops (the lab teacher's 7 mm leaves 2 mm of jaw on the shell)
GRASP_OFFSETS = (0.0, 0.0, 0.004)   # second try: the other axis; third: 4 mm higher (slopes, curved tops)
THIN = 0.018                 # m: parts lower than this (plates) are not turned to the side camera
NARROW = 0.1                 # rad jaw opening: 32 mm wide bricks hold at ~0.15-0.2; less is an edge or a stud
BIN_FOR = {'good': 'bin_good', 'circle': 'bin_structural'}   # every other defect goes to bin_reject
HUES = {'bin_good': 125, 'bin_reject': 0, 'bin_structural': 220}   # receptacle colours (degrees)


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

    def reachable(self, xyz, yaw, vertical, tol=.006):
        q, cost = self.solve(xyz, yaw, vertical_weight=vertical)
        return cost < .03 and self.position_error(q, xyz) < tol and not self.self_collides(q)

    def solve_pointing(self, xyz, forward, w=.3, iters=300, seed=None):
        """IK for the gripper frame at xyz with its tool axis along `forward` (5 joints, damped least squares)."""
        e, m = self.e, self.e.model
        d, idx = mj.MjData(m), e.vidx[:5]
        q = self.command() if seed is None else np.array(seed, float)
        d.qpos[:] = e.data.qpos
        jp, jr, goal = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.asarray(forward, float) / np.linalg.norm(forward)
        for _ in range(iters):
            d.qpos[e.qidx] = q
            mj.mj_forward(m, d)
            f = d.site_xmat[e.site].reshape(3, 3)[:, 0]
            mj.mj_jacSite(m, d, jp, jr, e.site)
            J = np.vstack([jp[:, idx], w * np.cross(jr[:, idx].T, f).T])
            err = np.r_[xyz - d.site_xpos[e.site], w * (goal - f)]
            q[:5] = np.clip(q[:5] + np.clip(J.T @ np.linalg.solve(J @ J.T + .008 ** 2 * np.eye(6), err), -.1, .1), *e.limits[:5].T)
        return q, float(np.linalg.norm(err[:3]))


class Skill:
    """A learned skill: a LeRobot checkpoint (ACT or SmolVLA) run in closed loop with the lab's PolicyRunner."""
    COLORS = {'bin_good': 'green', 'bin_reject': 'red', 'bin_structural': 'blue'}

    def __init__(self, checkpoint, prompt, device='cpu'):
        from src.control.policy import PolicyRunner
        self.runner, self.prompt = PolicyRunner(str(checkpoint), device=device), prompt
        self.top = any(k.endswith(('top', 'camera1')) for k in self.runner.cfg.image_features)

    def run(self, sorter, done, limit, extra_state=None, prompt=None):
        """Execute action chunks until done() or `limit` control ticks; the arm's tick limits every step."""
        e, ticks = sorter.e, 0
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
        return False


def grasp_height(node):
    """Gripper-frame height (the jaw tips) for a top grasp: 12 mm under the measured top, at least 7 mm above
    the table (the fixed jaw reaches 6 mm past the gripper frame; the lab teacher's plate height). The pads reach
    back from the tips, so a lower grasp holds more of the brick's shell."""
    return max(node['top_z'] - GRASP_BELOW_TOP, node['pos_3d'][2] - node['size_3d'][2] / 2 + .007)


class Sorter:
    def __init__(self, env, insp, log=print, skills=None, underside=True):
        """skills: optional learned skills {'grasp': Skill, 'release': Skill} or {'full': Skill}; scripted otherwise.
        underside: show good bricks' undersides to the side camera (False: decide from the views above)."""
        self.e, self.insp, self.log, self.arm, self.skills = env, insp, log, Arm(env), skills or {}
        self.underside = underside
        cfg = env.cfg
        self.open, self.closed, self.grasp_open = cfg['robot']['open'], cfg['robot']['closed'], cfg['teacher']['grasp_open']
        self.bins, self.events, self.nodes = {}, [], []
        self.watch, self.empty, self.phase = None, None, ''
        self.held = (.024, .012)  # height of the held brick, and how far its top is above the gripper frame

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
        votes = {k: np.mean((np.minimum(abs(hue - h), 360 - abs(hue - h)) < 30) & (sat > 60)) for k, h in HUES.items()}
        role = max(votes, key=votes.get)
        return role if votes[role] >= .25 else None

    def survey(self, boxes_only=False):
        """Park, look from above: brick nodes (3D) with their overhead crops; receptacles by role. With a brick in the
        gripper (boxes only), the arm parks slowly."""
        park = np.array(self.e.cfg['robot']['home'], float)
        park[5] = self.arm.command()[5]  # the parked pose opens the gripper; a held brick must stay held
        self.arm.move_joints(park, speed=.6 if boxes_only else 1.5)
        rgb, depth, _, K, T = self.e.camera('top', noise=False)
        dets = []
        for label, conf, box, mask in self.detect(rgb):
            role = self.box_role(rgb, mask) if label == 'bin' else 'brick'
            if role:
                dets.append(Detection(role, mask, conf))
        graph = SceneGraph(self.e.cfg['brick']['height_reject'])
        graph.update(dets, depth, K, T)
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
        self.bins.update(graph.bins)
        if boxes_only:
            return []
        nodes = list(graph.nodes.values())
        for n in nodes:
            ys, xs = np.nonzero(n['mask'])
            n['top_box'], n['top_rgb'] = np.array([xs.min(), ys.min(), xs.max(), ys.max()], float), rgb
            n['in_bin'] = n.get('in_bin') or inside_box(n, self.bins)
        self.nodes = nodes
        return nodes

    def judge(self, rgb, box):
        """(class, confidence, PatchCore score, class probabilities) for a crop."""
        probs, score = self.insp.judge(Inspector.crop(rgb, box))
        return self.insp.names[int(np.argmax(probs))], float(np.max(probs)), score, np.asarray(probs, float)

    def judge_at(self, camera, point):
        """Judge the brick at a world point in a camera image (the arm painted over), or None."""
        rgb, _, seg, K, T = self.e.camera(camera, noise=False)
        clean = remove_jaws(rgb, robot_mask(self.e, seg))
        uv = project(K, T, point)
        boxes = [b for label, _, b, _ in self.detect(clean, conf=.25) if label == 'brick']
        if uv is None or not boxes:
            return None
        box = min(boxes, key=lambda b: np.hypot((b[0] + b[2]) / 2 - uv[0], (b[1] + b[3]) / 2 - uv[1]))
        return self.judge(clean, box)

    def vote(self, views):
        """A confident defect in any view wins. Otherwise the views are averaged: good when the mean says good and
        no single view leans towards a defect, a defect class when the mean says so, unsure in between."""
        views = [v for v in views if v is not None]
        if not views:
            return 'unsure'
        defects = [v for v in views if v[0] != 'good' and v[1] >= CONF]
        if defects:
            return max(defects, key=lambda v: v[1])[0]
        good = self.insp.names.index('good')
        probs = np.array([v[3] for v in views])
        mean = probs.mean(axis=0)
        if mean[good] >= GOOD_MEAN and (1 - probs[:, good]).max() < DEFECT_MAX:
            return 'good'
        mean[good] = -1
        top = self.insp.names[int(np.argmax(mean))]
        # the blue box needs clear evidence of a circle; a weak one is still a defect (red box)
        return top if mean.max() >= (.65 if top == 'circle' else .5) else 'unsure'

    # ------------------------------------------------------------------ skills
    def approach(self, node, height, grip, vertical=.1):
        """Above the brick at `height` over its top: first high (clear of the neighbours) when the arm reaches that
        high, then straight down; a direct joint move from the parked pose can sweep the jaws through bricks."""
        p, yaw = node['pos_3d'], node['yaw']
        goal = np.r_[p[:2], node['top_z'] + height]
        for clear in (.10, .08):
            above = np.r_[p[:2], node['top_z'] + clear]
            if clear > height and self.arm.reachable(above, yaw, .025):
                self.arm.move(above, yaw, grip, vertical_weight=.025)
                return self.arm.follow_line(goal, yaw, grip, vertical_weight=vertical, speed=.2)
        return self.arm.move(goal, yaw, grip, vertical_weight=vertical)

    def inspect(self, node):
        """Orbit the wrist camera around the brick (top and four sides at an angle); when unsure, look again at the
        most suspicious side from closer."""
        self.approach(node, HOVER, self.open)
        base, centre, views = self.arm.command(), np.r_[node['pos_3d'][:2], node['top_z']], []
        for roll in ROLLS:
            q = base.copy()
            q[4] = np.clip(base[4] + roll, *self.e.limits[4])
            self.arm.hold(q, 14)
            views.append(self.judge_at('wrist', centre))
            if confident_defect(views[-1]):
                break  # a confident defect ends the inspection early
        decision = self.vote(views)
        if decision == 'unsure':  # look again, 1.5 cm closer, at the side that looked most suspicious
            good = self.insp.names.index('good')
            i = int(np.argmin([v[3][good] if v is not None else 0. for v in views]))
            self.arm.move(np.r_[node['pos_3d'][:2], node['top_z'] + HOVER - .015], node['yaw'], self.open, vertical_weight=.1)
            q = self.arm.command()
            q[4] = np.clip(q[4] + ROLLS[i], *self.e.limits[4])
            self.arm.hold(q, 14)
            again = self.judge_at('wrist', centre)
            if again is not None and again[0] == 'good' and again[1] >= CONF:
                views[i] = again  # a false alarm of that viewpoint (studs seen at an angle look like rings)
            else:
                views.append(again)
            decision = self.vote(views)
        return decision, views

    def confirm(self, node):
        """Triage: a defect seen from above needs one close view that is not confidently good."""
        self.approach(node, HOVER, self.open)
        view = self.judge_at('wrist', np.r_[node['pos_3d'][:2], node['top_z']])
        if view is not None and view[0] == 'good' and view[1] >= CONF:
            self.events.append(('triage overruled', node['triage']))
            return self.inspect(node)
        return (view[0] if confident_defect(view) else node['triage']), [view]

    def grasp(self, node, offset=0., approach=True):
        """Scripted top grasp from the hover pose (the slot a learned grasp policy takes over). approach=False starts
        from wherever the arm is (demonstration recording)."""
        p = node['pos_3d']
        if 'grasp' in self.skills:  # learned grasp from the same start pose as its demonstrations
            self.demo_start(node)
            self.skills['grasp'].run(self, lambda: self.gripping() and self.e.xyz[2] > p[2] + .045, 150)
            q = self.arm.command()  # close fully: a policy's half-closed command would stop an empty jaw mid-way
            q[-1] = self.closed
            self.close_jaws(q)
            return self.holding()
        if approach:
            self.approach(node, .055, self.grasp_open, vertical=.025)  # the lab teacher's approach weights
        self.held = (node['top_z'] - (node['pos_3d'][2] - node['size_3d'][2] / 2), node['top_z'] - grasp_height(node) - offset)
        self.arm.follow_line(np.r_[p[:2], grasp_height(node) + offset], node['yaw'], self.grasp_open, vertical_weight=.055, speed=.2)
        q = self.arm.command()
        q[-1] = self.closed
        self.close_jaws(q)
        self.arm.follow_line(self.e.xyz + [0, 0, .056], None, self.closed, vertical_weight=.012)
        self.close_jaws(self.arm.command())
        return self.holding()

    def demo_start(self, node):
        """Where the demonstrations started a learned skill: parked, then straight to 5.5 cm above the brick. (The
        high approach can end with the wrist turned the other way, a view the policy has never seen.)"""
        self.arm.move_joints(self.e.cfg['robot']['home'])
        self.arm.move(np.r_[node['pos_3d'][:2], node['top_z'] + .055], node['yaw'], self.grasp_open, vertical_weight=.025)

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

        def check():
            width = float(self.e.q[5])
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

    def show_underside(self):
        """Hold the brick on the side camera's radial line, underside facing it (a 5-joint arm can only point the
        tool radially), then upright again before the transport. (Side faces shown upright are no use: an upright
        gripper reaches only ~7 cm high, 33 cm from the camera, where the brick is ~30 px and mostly behind the jaws.)"""
        cid = self.e.model.camera('inspect').id
        cam = self.e.data.cam_xpos[cid].copy()
        ray = cam[:2] / np.linalg.norm(cam[:2])
        target = np.r_[.24 * ray, .17]
        q, err = self.arm.solve_pointing(target, cam - target)
        if err >= .02:  # the solver starts from the current joints; the parked pose is a better start here
            q, err = self.arm.solve_pointing(target, cam - target, seed=self.e.cfg['robot']['home'])
        if err >= .02:
            return None
        q[-1] = self.closed
        self.arm.move_joints(q, speed=.6)  # slowly: turning the brick sideways is where it slips
        view = self.judge_at('inspect', target + (cam - target) / np.linalg.norm(cam - target) * .02)
        self.arm.move(np.r_[.22 * ray, .07], None, self.closed, vertical_weight=.1)
        return view

    def box_seen(self, role):
        """With the arm above the box: is the box still where the survey measured it? The overhead camera looks at
        the box's measured outline; of its pixels that neither the arm (its pose and the camera are known) nor the
        held brick (a disc around the projected gripper) cover, enough must still have the box's colour. The
        detector is no help here: the arm hides most of the box."""
        rgb, _, seg, K, T = self.e.camera('top', noise=False)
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
        return float(np.mean((np.minimum(abs(hue - HUES[role]), 360 - abs(hue - HUES[role])) < 30) & (sat > 60))) >= .6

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
        spec = self.bins[role]
        xy = self.drop_point(role)
        path = [[*self.e.xyz[:2], CARRY_HEIGHT], [.225, self.e.xyz[1], CARRY_HEIGHT], [*xy, CARRY_HEIGHT]]
        if not self.arm.follow_path(path, None, self.closed, vertical_weight=.008, speed=.2):  # gentle: less slip
            raise BoxMissing('path to the box not reachable')
        if not self.box_seen(role):
            raise BoxMissing(f'{role} not under the gripper')
        if 'release' in self.skills:  # learned release from carry height, as demonstrated
            self.stop_watch()
            self.skills['release'].run(self, lambda: self.e.q[5] > self.grasp_open - .1 and self.e.xyz[2] > CARRY_HEIGHT - .02, 120)
            return
        # lower until the brick's bottom is 12 mm above the rim, then open
        self.arm.follow_line([*xy, spec['rim_z'] + .012 + self.held[0] - self.held[1]], None, self.closed, vertical_weight=.008)
        self.stop_watch()
        q = self.arm.command()
        q[-1] = self.grasp_open
        self.arm.hold(q, 15)
        self.arm.follow_line([*xy, CARRY_HEIGHT], None, self.grasp_open, vertical_weight=.008)

    def find_again(self, near, others, radius):
        """Survey and return the brick near `near` that is none of the other known bricks (by position), or None."""
        free = [n for n in self.survey() if not n['in_bin'] and all(np.linalg.norm(n['pos_3d'][:2] - o) > .02 for o in others)]
        return nearest(free, near, radius)

    # ------------------------------------------------------------------ the loop
    def sort_one(self, node, decision):
        """Grasp, show the brick to the side camera if it still looks good, carry it to its box; recover from failed
        grasps, slips and moved boxes."""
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
            return decision, 'out of reach'
        # The underside is the face nobody has seen yet. Plates are too thin to hold sideways (the jaws reach
        # 2 mm of their shell), so they keep the verdict from above; the log says so.
        thin = node['top_z'] - (node['pos_3d'][2] - node['size_3d'][2] / 2) < THIN
        attempt, slips, presented = 0, 0, decision != 'good' or thin or not self.underside
        if decision == 'good' and thin:
            self.events.append(('underside not shown', 'plate'))
        while attempt < len(GRASP_OFFSETS) and slips < 3:
            tried = node['yaw']
            ok = self.grasp(node, GRASP_OFFSETS[attempt])
            narrow = ok and self.e.q[5] < NARROW  # caught by an edge or a stud, not across the brick
            if not ok or narrow:
                self.events.append(('narrow grip' if narrow else 'grasp failed', attempt))
                attempt += 1
                self.let_go()
                node = self.find_again(node['pos_3d'][:2], others, .05)
                if node is None:
                    return decision, None
                if attempt == 1:  # the second try uses the other grasp axis: the measured yaw can be 90° off
                    off = lambda y: abs((y - tried + np.pi / 2) % np.pi - np.pi / 2)
                    node['yaw'] = max((node['yaw'], node['yaw'] + np.pi / 2), key=off)
                continue
            self.start_watch()
            try:
                if not presented:
                    self.phase = 'underside'
                    presented, bottom = True, self.show_underside()
                    self.events.append(('underside', f'{bottom[0]}:{bottom[1]:.2f}' if bottom else 'not seen'))
                    if bottom is not None and bottom[0] != 'good' and bottom[1] >= BOTTOM_CONF:
                        decision = bottom[0]
                role = BIN_FOR.get(decision, 'bin_reject')
                self.phase = 'carry'
                for _ in range(3):
                    try:
                        self.carry(role)
                        return decision, role
                    except BoxMissing as exc:  # look again from above, with the brick still in the gripper
                        self.events.append(('box missing', str(exc)))
                        self.survey(boxes_only=True)
                return decision, None
            except Lost as exc:  # step back: open, find the dropped brick and grasp it again
                self.events.append(('lost', f'{exc} ({self.phase})'))
                self.stop_watch()
                slips += 1
                where = self.e.xyz.copy()
                self.let_go()
                node = self.find_again(where, others, .15)
                if node is None:  # it fell into a box, or out of reach
                    return decision, None
            finally:
                self.stop_watch()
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
            cls, conf, _, _ = self.judge(n['top_rgb'], n['top_box'])
            n['triage'] = cls if cls != 'good' and conf >= TRIAGE_CONF else None
        return nodes

    def run(self, gt_bricks, max_cycles=20):
        """Sort until no brick is left on the table: obvious defects first, then free bricks before crowded ones
        (picking the free ones often frees the rest); a crowded brick is pushed apart once."""
        log = []
        self.calibrate_gripper()
        nodes = self.triage(self.survey())
        cycles, failures, pushed = 0, {}, set()
        while nodes and cycles < max_cycles:
            cycles += 1
            crowded = {id(n): any(xy_gap(n, o) < SINGULATE_GAP for o in nodes if o is not n) for n in nodes}
            node = min(nodes, key=lambda n: (n.get('triage') is None, crowded[id(n)], np.linalg.norm(n['pos_3d'][:2])))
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
            t0 = self.e.data.time
            if node.get('triage'):  # one close view confirms an overhead verdict, or the full inspection follows
                decision, views = self.confirm(node)
            else:
                decision, views = self.inspect(node)  # still unsure after the extra view: rejected, to be safe
            final, role = self.sort_one(node, decision)
            if role == 'out of reach':
                role, failures[key] = None, 2
            elif role is None:
                failures[key] = failures.get(key, 0) + 1
            log.append(dict(pos=np.round(node['pos_3d'], 3).tolist(), triage=node.get('triage'), views=[v[:2] if v else None for v in views],
                            decision=final, box=role, seconds=round(float(self.e.data.time - t0), 1)))
            self.log(f"  brick at {np.round(node['pos_3d'][:2], 3)}: {final} -> {role} ({log[-1]['seconds']} s)")
            nodes = self.triage(self.survey())
        return log


def confident_defect(view):
    return view is not None and view[0] != 'good' and view[1] >= CONF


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
