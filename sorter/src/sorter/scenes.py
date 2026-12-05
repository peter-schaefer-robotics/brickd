"""The lab's scenes, made harder for the sorter: bricks lie upright, on a long side or upside down, box bricks and
plates are hollow underneath like real Duplo, and a defect mark can be on any of the six faces. The side camera
becomes the inspection station: it sits on the table and looks up at a brick the arm holds above it.

The lab's own files stay untouched: `SceneEnv` builds the lab's scene (`Randomizer`) and reworks its MJCF before it
is compiled. The lab draws its marks on the top or the +y side; here they move to a face drawn uniformly from all six.
Every brick record gets `pose` (upright, side, upside_down) and `mark_face` (body frame: top, bottom, +x, -x, +y, -y;
None without a mark).
"""
import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import src.sim.env as lab_env
from src.common import config
from src.sim.env import SO101Env
from src.sim.randomizer import Randomizer

POSES = {'upright': .5, 'side': .3, 'upside_down': .2}   # box bricks; plates lie upright or upside down
PLATE_POSES = {'upright': .75, 'upside_down': .25}
FACES = ('top', 'bottom', '+x', '-x', '+y', '-y')
NORMALS = {'top': (0, 0, 1), 'bottom': (0, 0, -1), '+x': (1, 0, 0), '-x': (-1, 0, 0), '+y': (0, 1, 0), '-y': (0, -1, 0)}
WALL = .0016                  # Duplo wall and top thickness (src/vision/sim_data.py)
TUBE, PITCH = .0066, .0159    # underside tube radius, stud pitch
RIM_GRIP = .6                 # friction share for a 2x4 held across studs and open underside (see LabScene.build)
HOLLOW = ('brick_2x2', 'brick_2x4', 'duplo', 'plate_2x4')

# Inspection station: the gripper frame holds the brick here, tool pointing down; the camera looks up at it from
# 10 cm, 45 degrees below, on the side away from the robot base. (The arm can tilt the tool outwards, not inwards:
# its wrist is near its limit here, so only a camera outside sees the hollow underside better when the tool tilts.)
STATION = np.array([.06, -.18, .08])
_OUT = STATION[:2] / np.linalg.norm(STATION[:2])
STATION_CAMERA = np.r_[STATION[:2] + .07 * _OUT, STATION[2] - .07]


def _f(v):
    return ' '.join(f'{float(x):.6g}' for x in np.ravel(v))


def _vec(e, key):
    return np.array([float(x) for x in e.get(key).split()])


# Where the overhead camera stands. "corner": the kit's RealSense D415 on a tall desk mount at the front corner of
# the table, looking back at the workspace (the pose fitted on the real kit, now the default in
# configs/sim_env.yaml: 640x480, vertical field of view 43.4 degrees). "overhead": straight down above the middle of
# the table, the sorter's earlier view; it needs a boom over the table, which the kit does not have.
CAMERA_PROFILES = {
    'corner': {},
    'overhead': {'top': {'pos': [0.24, 0, 0.68], 'xyaxes': [1, 0, 0, 0, 1, 0], 'fovy': 52}},
}
CAMERA_PROFILE = 'corner'
# The station camera is the kit's 2K webcam (it can focus at 10 cm; the D415 has a fixed focus and blurs there). Its
# exact model is unknown, so its vertical field of view is an assumption to set on the real setup.
STATION_FOVY = 55


def station_config(cfg, profile=None):
    """The lab config with the side camera moved to the station (and the third, blue bin on, as in the sorter), the
    overhead camera as in the camera profile (default CAMERA_PROFILE)."""
    cfg = copy.deepcopy(cfg)
    cfg['bins']['structural_bin'] = True
    cfg['bins']['random_colors'] = False  # the sorter tells the boxes apart by colour (the VLA bench draws them at random)
    cfg['cameras'].update(copy.deepcopy(CAMERA_PROFILES[profile or CAMERA_PROFILE]))
    cfg['cameras']['inspect'] = {'pos': STATION_CAMERA.tolist(), 'target': STATION.tolist(), 'fovy': STATION_FOVY}
    return cfg


class LabScene(Randomizer):
    """The lab's randomizer with poses, hollow undersides, marks on all faces and the station light.
    Training-data options (src/sorter/collect.py): extra_marks, the chance that an unmarked box brick gets a lab-style
    mark too; pips, the chance that a brick gets a small moulding pip (a 1.4-2.8 mm dot a little darker or lighter
    than the brick, on any face: real bricks have injection points and logos, which are not defects); palette, extra
    brick colours (real event bricks may be white or grey, the lab's are red, blue, yellow and green)."""
    extra_marks = 0.
    pips = 0.
    palette = ()
    offcentre = False  # marks shrunk and shifted anywhere on their face (evaluation and training option)
    near_boxes = 0     # evaluation: this many bricks lie against a receptacle's outer wall
    in_box = 0         # evaluation: this many bricks start inside a receptacle (fell in unnoticed)
    layout = 'ring'    # ring: no box next to the station; lab: the lab's layout, where in half the scenes a box
                       # stood 7 cm from the station point and bricks dropped there fell in
    # Box centres around the reach: one on the far side of the bricks, one out on the station's side, its near edge
    # 13 cm from the station point (the lab's: 6-11 cm). Both +y would have been the cleanest ring, but the corner
    # camera cuts a box at (0.27, 0.185) at the image edge and measured it 4 cm off; at (0.31, -0.17) the carry path
    # fell 5-8 cm short of the box in 4 of 4 scenes, at (0.27, -0.165) it reached it in all.
    RING_SLOTS = ((0.230, 0.165), (0.270, -0.165))
    charuco = None     # calibration test (src/sorter/calibrate.py): (x, y, yaw degrees) of a ChArUco board on the table

    def build(self, path, task, **kw):
        root = ET.fromstring(super().build(path, task, **kw))
        world = root.find('worldbody')
        self.root_asset = root.find('asset') if root.find('asset') is not None else ET.SubElement(root, 'asset')
        rng = np.random.default_rng([self.seed, 2027])  # own stream: the lab's scene draws stay as they were
        tilt = Rotation.from_matrix(self.table_rotation)
        self.add_station(world)
        if self.layout == 'ring':
            self.ring_layout(world, np.random.default_rng([self.seed, 2029]), tilt)
        for b in self.bricks:
            body = world.find(f"body[@name='{b.name}']")
            b.pose, b.mark_face = 'upright', None
            if b.kind not in HOLLOW or b.fused or body is None:
                continue
            shell = body.find(f"geom[@name='{b.name}_shell']")
            if shell is None or shell.get('type') != 'box':
                continue
            if self.palette and rng.random() < .5:
                colour = _f([*self.palette[int(rng.integers(len(self.palette)))], 1])
                for g in body.findall('geom'):
                    if '_mark' not in g.get('name', '') and g.get('rgba'):
                        g.set('rgba', colour)
            self.hollow(body, b.name, shell)
            if self.extra_marks and not b.defective and not b.kind.startswith('plate') and rng.random() < self.extra_marks:
                self.add_marks(body, b, shell, rng)
            if self.pips and rng.random() < self.pips:
                self.add_pip(body, b, shell, rng)
            marks = [g for g in body.findall('geom') if g.get('name', '').startswith(b.name + '_mark')]
            if marks:
                b.mark_face = str(rng.choice(FACES))
                self.move_marks(marks, b, shell, b.mark_face, rng if self.offcentre else None)
            poses = PLATE_POSES if b.kind.startswith('plate') else POSES
            b.pose = str(rng.choice(list(poses), p=list(poses.values())))
            if b.pose == 'side' and b.kind == 'brick_2x4':
                # Held across its studs and its open underside, where a real jaw rests on a thin rim; the hidden solid
                # collider would grip far better than that, so this brick's contacts get less friction.
                shell.set('priority', '3')
                shell.set('friction', _f([self.jaw_friction(root) * RIM_GRIP, .005, .0001]))
            if b.pose != 'upright':
                turn = 180. if b.pose == 'upside_down' else float(rng.choice([90., -90.]))
                rot = tilt * Rotation.from_euler('z', b.yaw) * Rotation.from_euler('x', turn, degrees=True)
                half = b.size[1] / 2 if b.pose == 'side' else b.size[2] / 2
                p = tilt.inv().apply(_vec(body, 'pos'))
                b.pos = tilt.apply([p[0], p[1], half + .0008])
                body.set('pos', _f(b.pos))
                body.set('quat', _f(np.roll(rot.as_quat(), 1)))
        for b in self.bricks:
            b.placed = None
        if self.charuco is not None:
            self.add_charuco(root, world, *self.charuco)
        if self.near_boxes or self.in_box:
            self.place_by_boxes(world, np.random.default_rng([self.seed, 2028]), tilt)
        self.solid_bin_floors(root, world)
        return ET.tostring(root, encoding='unicode')

    @staticmethod
    def solid_bin_floors(root, world):
        """MuJoCo's own collision detection, with box and bowl floors 24 mm thick below their surface. The lab turned
        it off for libccd, because curved bricks fell through the 4 mm floors (their hull meshes passed a thin box in
        one step). With libccd, though, the studs of a 2x4 lying on its side sink 3 mm into the moving jaw when it
        closes and stay hooked there after it opens: 0 of 3 released, against 3 of 3 with MuJoCo's detection. A thick
        floor stops the falling through instead (the boxes are fixed bodies, so the floor may reach into the table)."""
        flag = root.find('option').find('flag')
        if flag is not None:
            flag.set('nativeccd', 'enable')
        for body in world.findall('body'):
            if not body.get('name', '').startswith('bin_'):
                continue
            base = body.find(f"geom[@name='{body.get('name')}_base']")
            if base is None:
                continue
            size = _vec(base, 'size')
            size[-1] = .012
            base.set('size', _f(size))
            base.set('pos', _f([0, 0, .004 - .012]))

    def place_by_boxes(self, world, rng, tilt):
        """Evaluation scenes: `in_box` bricks start inside a receptacle (one that fell in unnoticed) and `near_boxes`
        bricks lie against a receptacle's outer wall, touching it or up to 8 mm off, along the wall or end-on. Each
        moved brick keeps its resting pose; the spot must be within reach (12-31 cm) and 5 cm from other bricks,
        other receptacles and the station camera. A brick with no such spot stays where it was."""
        half_in, t = np.array(self.c['bins']['inner_half']), .004
        movable = [b for b in self.bricks if not b.fused and world.find(f"body[@name='{b.name}']") is not None]
        order = rng.permutation(len(movable))
        jobs = ['in'] * min(self.in_box, len(movable)) + ['near'] * self.near_boxes
        for job, k in zip(jobs, order):
            b = movable[k]
            body = world.find(f"body[@name='{b.name}']")
            old = Rotation.from_quat(np.roll(_vec(body, 'quat'), -1)) if body.get('quat') else tilt * Rotation.from_euler('z', b.yaw)
            local = Rotation.from_euler('z', b.yaw).inv() * tilt.inv() * old  # the resting pose without the yaw
            z = tilt.inv().apply(_vec(body, 'pos'))[2]
            for _ in range(40):
                name = str(rng.choice(sorted(self.bins)))
                c, bowl = np.asarray(self.bins[name], float), self.bin_specs[name]['kind'] == 'bowl'
                if job == 'in':
                    yaw = float(rng.uniform(-np.pi, np.pi))
                    ext = np.abs((Rotation.from_euler('z', yaw) * local).as_matrix()) @ (np.asarray(b.size) / 2)
                    if bowl:
                        a, rad = rng.uniform(0, 2 * np.pi), rng.uniform(0, max(self.bin_specs[name]['radius'] - np.linalg.norm(ext[:2]) - .005, 0))
                        xy = c + rad * np.array([np.cos(a), np.sin(a)])
                    else:
                        xy = c + rng.uniform(-1, 1, 2) * np.maximum(half_in - ext[:2] - .005, 0)
                    height = z + .0045
                else:
                    if bowl:
                        a = rng.uniform(0, 2 * np.pi)
                        normal, outer = np.array([np.cos(a), np.sin(a)]), self.bin_specs[name]['radius'] + t
                    else:
                        axis, sign = int(rng.integers(2)), float(rng.choice([-1., 1.]))
                        normal = np.eye(2)[axis] * sign
                        outer = half_in[axis] + t
                    tangent = np.array([-normal[1], normal[0]])
                    yaw = float(np.arctan2(tangent[1], tangent[0]) + rng.choice([0., np.pi / 2]) + rng.uniform(-.25, .25))
                    R = (Rotation.from_euler('z', yaw) * local).as_matrix()
                    reach = float(np.sum(np.abs(R.T @ np.r_[normal, 0.]) * np.asarray(b.size) / 2))  # half extent along the normal
                    along = 0. if bowl else rng.uniform(-1, 1) * max(half_in[1 - axis] - .02, 0)
                    xy = c + normal * (outer + reach + rng.uniform(0, .008)) + tangent * along
                    height = z
                others = [tilt.inv().apply(o.pos)[:2] for o in self.bricks if o is not b]
                clear = (.12 < np.linalg.norm(xy) < .31 and np.linalg.norm(xy - STATION_CAMERA[:2]) > .06
                         and all(np.linalg.norm(xy - o) > .05 for o in others)
                         and all(np.linalg.norm(xy - np.asarray(v)) > (.075 if self.bin_specs[n]['kind'] == 'bowl' else .11) for n, v in self.bins.items() if n != name))
                if clear:
                    b.pos, b.yaw, b.placed = tilt.apply([xy[0], xy[1], height]), yaw, f'{job} {name}'
                    body.set('pos', _f(b.pos))
                    body.set('quat', _f(np.roll((tilt * Rotation.from_euler('z', yaw) * local).as_quat(), 1)))
                    break

    @staticmethod
    def add_charuco(root, world, x, y, yaw):
        """A printed ChArUco board lying flat on the table, visual only: its corner (the board frame's origin) at
        (x, y), the rows of squares along yaw (see src/sorter/calibrate.py: base_from_board)."""
        import tempfile
        import cv2
        from src.sorter.calibrate import SQUARE_M, SQUARES, board_image
        margin = .005
        path = Path(tempfile.gettempdir()) / 'charuco_board_sim.png'
        cv2.imwrite(str(path), board_image(px_per_m=6000, margin_m=margin))
        asset = root.find('asset')
        ET.SubElement(asset, 'texture', {'name': 'charuco', 'type': '2d', 'file': str(path)})
        ET.SubElement(asset, 'material', {'name': 'charuco', 'texture': 'charuco', 'texuniform': 'false', 'texrepeat': '1 1',
                                          'specular': '0', 'shininess': '0', 'reflectance': '0'})
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        right, down = np.array([c, s, 0.]), np.array([s, -c, 0.])  # the image's right and down on the table
        w, h = SQUARES[0] * SQUARE_M, SQUARES[1] * SQUARE_M
        centre = np.array([x, y, .0006]) + right * w / 2 + down * h / 2
        up = -down  # the geom's local y: the image's up, so the local frame is right-handed with z out of the table
        ET.SubElement(world, 'geom', {'name': 'charuco_board', 'type': 'box', 'material': 'charuco',
                                      'size': _f([w / 2 + margin, h / 2 + margin, .0005]), 'pos': _f(centre),
                                      'xyaxes': _f(np.r_[right, up]), 'contype': '0', 'conaffinity': '0'})

    @staticmethod
    def jaw_friction(root):
        g = root.find(".//geom[@class='collision_gripper']")
        if g is None:
            g = root.find(".//geom[@class='collision_gripper_mesh']")
        return float(g.get('friction').split()[0]) if g is not None and g.get('friction') else .8

    def ring_layout(self, world, rng, tilt):
        """The good and reject boxes around the reach and away from the station (RING_SLOTS): a brick that slips at
        the station, or while it is carried there, lands on free table where it can be picked up again. Which box
        takes which slot is drawn per scene; the blue bowl stays in front."""
        slots = list(self.RING_SLOTS)
        if rng.random() < .5:
            slots.reverse()
        for name, (x, y) in zip(('bin_good', 'bin_reject'), slots):
            body = world.find(f"body[@name='{name}']")
            if body is None:
                continue
            xy = np.array([x, y]) + rng.uniform(-.008, .008, 2)
            self.bins[name] = xy
            body.set('pos', _f(tilt.apply([*xy, 0])))

    def add_station(self, world):
        """A small light next to the station camera (an upward-looking camera otherwise sees the brick's dark
        underside against the room) and the camera's housing on the table."""
        aim = STATION - STATION_CAMERA
        aim /= np.linalg.norm(aim)
        ET.SubElement(world, 'light', {'name': 'station_light', 'pos': _f(STATION_CAMERA + [0, 0, .012]), 'dir': _f(aim),
                                       'diffuse': '.55 .55 .55', 'specular': '.1 .1 .1', 'directional': 'false',
                                       'castshadow': 'false', 'cutoff': '60', 'exponent': '2'})
        back = aim[:2] / np.linalg.norm(aim[:2])
        ET.SubElement(world, 'geom', {'name': 'station_housing', 'type': 'box', 'size': '.014 .014 .009',
                                      'pos': _f(np.r_[STATION_CAMERA[:2] - .024 * back, .009]),  # behind the lens
                                      'rgba': '.12 .12 .13 1', 'contype': '0', 'conaffinity': '0'})
        # The room behind the brick as the station camera sees it (MuJoCo's empty background is black): a ceiling
        # and walls, plain light grey; src/sorter/collect.py varies their colour and glow.
        asset = self.root_asset
        ET.SubElement(asset, 'material', {'name': 'backdrop', 'rgba': '.78 .78 .76 1', 'emission': '0'})
        walls = [('backdrop_wall_s', [.2, -.9, .75], [1.2, .01, .8]), ('backdrop_wall_n', [.2, .9, .75], [1.2, .01, .8]),
                 ('backdrop_wall_w', [-.7, 0, .75], [.01, .9, .8]), ('backdrop_wall_e', [1.1, 0, .75], [.01, .9, .8])]
        for name, pos, size in walls + [('backdrop_ceiling', [.2, 0, 1.55], [1.0, 1.0, .01])]:
            ET.SubElement(world, 'geom', {'name': name, 'type': 'box', 'pos': _f(pos), 'size': _f(size), 'material': 'backdrop',
                                          'contype': '0', 'conaffinity': '0'})

    @staticmethod
    def hollow(body, name, shell):
        """Make the brick look hollow underneath, as a real Duplo brick or plate: a top plate, four 1.6 mm walls and
        the tubes, all visual. The solid shell stays as the collider, hidden from the cameras (geom group 3): jaws
        closing on 1.6 mm walls pass through them in MuJoCo (every grasp failed in a test), and the outside, where
        the jaws and the table touch, is the same."""
        hx, hy, hz = _vec(shell, 'size')
        c = _vec(shell, 'pos')
        t, rgba = WALL, shell.get('rgba')
        shell.set('group', '3')
        h_wall = 2 * hz - t
        parts = [('top', [hx, hy, t / 2], [0, 0, hz - t / 2])]
        for k, sign in enumerate((-1, 1)):
            parts.append((f'wallx{k}', [t / 2, hy, h_wall / 2], [sign * (hx - t / 2), 0, -t / 2]))
            parts.append((f'wally{k}', [hx - t, t / 2, h_wall / 2], [0, sign * (hy - t / 2), -t / 2]))
        visual = {'contype': '0', 'conaffinity': '0', 'mass': '0'}
        for part, size, pos in parts:
            ET.SubElement(body, 'geom', {'name': f'{name}_{part}', 'type': 'box', 'size': _f(size), 'pos': _f(c + pos),
                                         'rgba': rgba, **visual})
        dark = _f([*(_vec(shell, 'rgba')[:3] * .3), 1])
        n = max(1, int(round(2 * hx / PITCH)) - 1)
        radius = min(TUBE, hy - t - .0005)
        for k in range(n):
            x = (k - (n - 1) / 2) * PITCH
            ET.SubElement(body, 'geom', {'name': f'{name}_tube{k}', 'type': 'cylinder', 'size': _f([radius, h_wall / 2]),
                                         'pos': _f(c + [x, 0, -t / 2]), 'rgba': rgba, **visual})
            ET.SubElement(body, 'geom', {'name': f'{name}_tubehole{k}', 'type': 'cylinder', 'size': _f([radius * .75, 5e-5]),
                                         'pos': _f(c + [x, 0, -hz - 6e-5]), 'rgba': dark, **visual})

    @staticmethod
    def add_pip(body, b, shell, rng):
        """A small moulding pip on a random face: not a defect (named _pip, never _mark)."""
        hx, hy, hz = _vec(shell, 'size')
        cz = _vec(shell, 'pos')[2]
        face = str(rng.choice(FACES))
        n = np.array(NORMALS[face], float)
        u, v = rng.uniform(-.6, .6, 2)
        half = np.array([hx, hy, hz])
        pos = np.array([0., 0., cz]) + n * (half + .00012)
        free = [k for k in range(3) if n[k] == 0]
        pos[free[0]] += u * half[free[0]]
        pos[free[1]] += v * half[free[1]]
        if face == 'bottom':
            pos[2] = cz + hz - WALL - .00012  # inside the hollow underside, on its ceiling
        axis = {'top': (0, 0, 0), 'bottom': (0, 0, 0), '+x': (0, 90, 0), '-x': (0, 90, 0), '+y': (90, 0, 0), '-y': (90, 0, 0)}[face]
        shade = _vec(shell, 'rgba')[:3] * rng.uniform(.55, .9) if rng.random() < .7 else np.minimum(_vec(shell, 'rgba')[:3] + .12, 1)
        ET.SubElement(body, 'geom', {'name': f'{b.name}_pip', 'type': 'cylinder', 'size': _f([rng.uniform(.0007, .0014), .0001]),
                                     'pos': _f(pos), 'euler': _f(axis), 'rgba': _f([*shade, 1]), 'contype': '0',
                                     'conaffinity': '0', 'mass': '0'})

    @staticmethod
    def add_marks(body, b, shell, rng):
        """A mark as the lab draws them (cross, circle or two-stroke scratch of thin dark capsules), on the top."""
        pattern = str(rng.choice(['cross', 'circle', 'scratch']))
        if pattern == 'cross':
            segments = [((-.009, -.009), (.009, .009)), ((-.009, .009), (.009, -.009))]
        elif pattern == 'circle':
            pts = [(.009 * np.cos(a), .009 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 13)]
            segments = list(zip(pts[:-1], pts[1:]))
        else:
            segments = [((-.011, -.006), (.008, .003)), ((-.006, .007), (.006, -.003))]
        z = _vec(shell, 'pos')[2] + _vec(shell, 'size')[2] + .0002
        for j, (a, d) in enumerate(segments):
            ET.SubElement(body, 'geom', {'name': f'{b.name}_mark{j}', 'type': 'capsule', 'fromto': _f([*a, z, *d, z]),
                                         'size': '.00075', 'mass': '0', 'contype': '0', 'conaffinity': '0',
                                         'rgba': '.015 .015 .015 1'})
        b.defective, b.side = True, False

    @staticmethod
    def move_marks(marks, b, shell, face, rng=None):
        """Redraw the lab's mark (its strokes, in face coordinates) on another face. Bottom marks go on the ceiling
        of the hollow underside. With rng, the mark is also shrunk to 55-100 % and shifted to a random spot that
        keeps it on the face (off-centre marks; the lab draws them centred)."""
        hx, hy, hz = _vec(shell, 'size')
        cz = _vec(shell, 'pos')[2]
        strokes = []
        for g in marks:
            a = _vec(g, 'fromto').reshape(2, 3)
            if b.side:  # the lab's side marks: [u, +y face, v * .65 - .002]
                uv = np.c_[a[:, 0], (a[:, 2] + .002) / .65]
            else:
                uv = a[:, :2]
            u, v = uv[:, 0], uv[:, 1]
            side_v = v * .65 - .002
            strokes.append({'top': np.c_[u, v, np.full(2, cz + hz + .0002)],
                            'bottom': np.c_[u * .9, v * .9, np.full(2, cz + hz - WALL - .0002)],
                            '+y': np.c_[u, np.full(2, hy + .0002), side_v], '-y': np.c_[-u, np.full(2, -hy - .0002), side_v],
                            '+x': np.c_[np.full(2, hx + .0002), -u, side_v], '-x': np.c_[np.full(2, -hx - .0002), u, side_v]}[face])
        if rng is not None:
            free = [k for k in range(3) if np.ptp(np.concatenate(strokes)[:, k]) > 1e-6]  # the face's two in-plane axes
            m = .0015
            lo_face = np.array([-hx + m, -hy + m, cz - hz + m])
            hi_face = np.array([hx - m, hy - m, cz + hz - m])
            if face == 'bottom':
                lo_face[:2] += WALL
                hi_face[:2] -= WALL
            pts = np.concatenate(strokes)
            centre = (pts.min(0) + pts.max(0)) / 2
            scale = rng.uniform(.55, 1.)
            shift = np.zeros(3)
            for k in free:
                half = (pts[:, k].max() - pts[:, k].min()) / 2 * scale
                shift[k] = rng.uniform(lo_face[k] + half, hi_face[k] - half) - centre[k] if hi_face[k] - lo_face[k] > 2 * half else 0.
            for i, s in enumerate(strokes):
                s = s.copy()
                s[:, free] = centre[free] + (s[:, free] - centre[free]) * scale + shift[free]
                strokes[i] = s
        for g, pts in zip(marks, strokes):
            g.set('fromto', _f(pts))


class SceneEnv(SO101Env):
    """SO101Env on LabScene scenes, with the station camera."""

    def __init__(self, cfg=None, **kw):
        super().__init__(cfg=station_config(cfg or config()), **kw)

    def reset(self, *, seed=None, options=None):
        lab_randomizer = lab_env.Randomizer
        lab_env.Randomizer = LabScene  # only while this environment builds its scene
        try:
            return super().reset(seed=seed, options=options)
        finally:
            lab_env.Randomizer = lab_randomizer


def mark_direction(env, brick):
    """Where the marked face points in the world right now: up, down or side (None without a mark)."""
    if brick.mark_face is None:
        return None
    n = env.data.body(brick.name).xmat.reshape(3, 3) @ np.array(NORMALS[brick.mark_face], float)
    return 'up' if n[2] > .7 else 'down' if n[2] < -.7 else 'side'
