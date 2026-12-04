"""Randomized MuJoCo scenes for brick detection and close-up defect inspection.

Each scene holds the SO-101 arm (Menagerie meshes), a textured table, receptacles, clutter and
1-8 Duplo or LEGO bricks, some of them defective. It renders one overhead view with YOLO-seg labels
for every visible brick, then close-ups of up to three free bricks, as the wrist camera would see
them after the arm approached. All labels come from the simulator: segmentation IDs give masks and
boxes, the scene specification gives brick type, colour, pose and defect. Ranges: configs/vision_sim.yaml.

    python -m src.vision.sim_data --out datasets/vision_sim --scenes 600 --workers 4

Output: detect/{train,val,test}/{images,labels} (YOLO-seg, class 0 = brick), detect/data.yaml,
inspect/{train,val,test}/<class>/ (256 px close-up crops), meta/<split>/<scene>.json, preview.jpg.
"""
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context
from pathlib import Path

if sys.platform == 'darwin':
    os.environ.setdefault('MUJOCO_GL', 'cgl')
else:
    os.environ.setdefault('MUJOCO_GL', 'egl' if os.path.exists('/dev/dri/renderD128') else 'osmesa')

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from src.common import JOINTS, ROOT, config
from src.sim import duplo

MENAGERIE = ROOT / 'assets/so101/menagerie/so101.xml'
CLASSES = ('good', 'circle', 'cross', 'mark', 'tape', 'stain')
MARKS = ('line', 'triangle', 'asterisk', 'star5', 'star6', 'check', 'zigzag')  # class 'mark'; plus = rotated cross, minus = short line
SYSTEMS = {  # stud pitch, brick and plate height, stud radius and height, wall, underside tube and post radius
    'duplo': dict(pitch=duplo.PITCH, brick=duplo.BRICK_H, plate=duplo.PLATE_H, stud_r=duplo.STUD_R,
                  stud_h=duplo.STUD_H, wall=.0016, tube=.0066, post=.0035),
    'lego': dict(pitch=.0079, brick=.0096, plate=.0032, stud_r=.0024, stud_h=.0017, wall=.0012, tube=.00325, post=.0016),
}


def s(v):
    return ' '.join(f'{float(x):.6g}' for x in np.ravel(v))


def quat(R):
    return np.roll(Rotation.from_matrix(R).as_quat(), 1)  # MuJoCo order w x y z


def add(parent, tag, **kw):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in kw.items()})


def pick(r, weights):
    keys = list(weights)
    p = np.array([float(weights[k]) for k in keys])
    return keys[r.choice(len(keys), p=p / p.sum())]


def rot_z(a):
    return Rotation.from_euler('z', a).as_matrix()


def kelvin_rgb(k):
    """Rough white point of a light source between 2700 K (warm) and 6500 K (daylight)."""
    t = np.clip((k - 2700) / 3800, 0, 1)
    return np.array([1.0, .76, .52]) * (1 - t) + np.array([.92, .96, 1.0]) * t


def jitter_color(rgb, r, hsv):
    px = (np.clip(np.array(rgb, np.float32), 0, 1) * 255).astype(np.uint8)[None, None]
    h, sat, v = cv2.cvtColor(px, cv2.COLOR_RGB2HSV_FULL)[0, 0].astype(float)
    h = (h + r.uniform(-hsv[0], hsv[0]) * 256 / 360) % 256
    sat = np.clip(sat * (1 + r.uniform(-hsv[1], hsv[1])), 0, 255)
    v = np.clip(v * (1 + r.uniform(-hsv[2], hsv[2])), 0, 255)
    out = cv2.cvtColor(np.array([[[h, sat, v]]], np.uint8), cv2.COLOR_HSV2RGB_FULL)[0, 0] / 255
    return [round(float(x), 4) for x in out]


def rect_overlap(a, b, gap=0.0):
    """Separating-axis test for rotated rectangles (centre, half extents, angle), grown by gap."""
    (ca, ea, ta), (cb, eb, tb) = a, b
    d = np.asarray(cb, float) - np.asarray(ca, float)
    ua = [np.array([np.cos(ta), np.sin(ta)]), np.array([-np.sin(ta), np.cos(ta)])]
    ub = [np.array([np.cos(tb), np.sin(tb)]), np.array([-np.sin(tb), np.cos(tb)])]
    for n in ua + ub:
        ra = sum(e * abs(n @ u) for e, u in zip(ea, ua))
        rb = sum(e * abs(n @ u) for e, u in zip(eb, ub))
        if abs(d @ n) > ra + rb + gap:
            return False
    return True


@dataclass
class Brick:
    name: str
    system: str
    nx: int                     # studs along the long body axis x
    ny: int
    plate: bool
    color: str
    rgb: list
    pose: str                   # upright | side | upside_down
    yaw: float
    xy: list = field(default_factory=lambda: [0.0, 0.0])
    z: float = 0.0
    defect: str = 'good'
    mark: str = ''              # shape of a 'mark' defect
    support: int = -1           # index of the brick it sits on
    covered: bool = False       # another brick sits on it

    def dims(self):
        d = SYSTEMS[self.system]
        return d, self.nx * d['pitch'], self.ny * d['pitch'], d['plate'] if self.plate else d['brick']

    def pose_matrix(self):
        tilt = {'upright': 0, 'side': 90, 'upside_down': 180}[self.pose]
        return rot_z(self.yaw) @ Rotation.from_euler('x', tilt, degrees=True).as_matrix()

    def footprint(self):
        """Table footprint (centre offset, half extents in the yaw frame) and resting height of the body centre."""
        d, L, W, H = self.dims()
        corners = np.array([[x, y, z] for x in (-L / 2, L / 2) for y in (-W / 2, W / 2) for z in (-H / 2, H / 2 + d['stud_h'])])
        c = corners @ (rot_z(-self.yaw) @ self.pose_matrix()).T
        lo, hi = c.min(0), c.max(0)
        return (lo[:2] + hi[:2]) / 2, (hi[:2] - lo[:2]) / 2, -lo[2]

    def rect(self, xy=None):
        offset, half, _ = self.footprint()
        xy = np.asarray(self.xy if xy is None else xy, float)
        return xy + rot_z(self.yaw)[:2, :2] @ offset, half, self.yaw

    def top(self):
        return self.z + self.dims()[3] / 2

    def stud_xy(self, j):
        d = SYSTEMS[self.system]
        return np.array([(j // self.ny - (self.nx - 1) / 2) * d['pitch'], (j % self.ny - (self.ny - 1) / 2) * d['pitch']])


# ----------------------------------------------------------------------------- scene sampling

def sample_bricks(r, c, obstacles):
    b = c['bricks']
    lo, hi = np.array(c['area'][0]), np.array(c['area'][1])
    bricks, rects = [], list(obstacles)
    for i in range(int(r.integers(b['count'][0], b['count'][1] + 1))):
        kind = pick(r, b['kinds'])
        plate = kind.startswith('plate')
        ny, nx = sorted(int(k) for k in kind.split('_')[-1].split('x'))
        pose = pick(r, b['pose']) if not plate else ('upright' if r.random() < .75 else 'upside_down')
        color = pick(r, {k: v[0] for k, v in b['colors'].items()})
        brick = Brick(f'brick{i}', pick(r, b['system']), nx, ny, plate, color,
                      jitter_color(b['colors'][color][1:], r, b['hsv_jitter']), pose, float(r.uniform(-np.pi, np.pi)))
        bases = [k for k, o in enumerate(bricks) if o.pose == 'upright' and not o.covered and o.system == brick.system]
        placed = False
        if pose == 'upright' and bases and r.random() < b['stack']:
            k = int(r.choice(bases))
            base = bricks[k]
            brick.yaw = base.yaw + float(r.choice([0, np.pi / 2]))
            shift = (int(r.integers(-1, 2)) * SYSTEMS[brick.system]['pitch']) * rot_z(base.yaw)[:2, 0]
            brick.xy = list(np.asarray(base.xy) + shift)
            if not any(rect_overlap(brick.rect(), o, .001) for j, o in enumerate(rects) if j != len(obstacles) + k):
                brick.support, base.covered, brick.z = k, True, base.top() + brick.dims()[3] / 2
                rects.append(brick.rect())
                placed = True
        if not placed:
            gap = .001 if r.random() < b['touching'] else r.uniform(*b['clearance'])
            for _ in range(60):
                xy = r.uniform(lo, hi)
                if not any(rect_overlap(brick.rect(xy), o, gap) for o in rects):
                    brick.xy, brick.z = list(xy), brick.footprint()[2]
                    rects.append(brick.rect())
                    placed = True
                    break
        if not placed:
            continue
        if pose != 'upside_down' and r.random() < c['defects']['probability']:
            brick.defect = pick(r, c['defects']['types'])
            if brick.defect == 'mark':
                brick.mark = str(r.choice(MARKS))
        brick.name = f'brick{len(bricks)}'
        bricks.append(brick)
    for b_ in bricks:  # a brick that carries another one cannot be inspected from above
        if b_.support >= 0:
            bricks[b_.support].covered = True
    return bricks


def smooth_noise(r, n, scale):
    x = np.cumsum(r.normal(0, 1, n))
    x -= np.linspace(x[0], x[-1], n)
    return x / (np.abs(x).max() + 1e-9) * scale


def wobble(a, b, r, amp, n=8):
    """Hand-drawn stroke from a to b: points with smooth sideways noise."""
    a, d = np.asarray(a, float), np.asarray(b, float) - np.asarray(a, float)
    side = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-12)
    return a + np.linspace(0, 1, n)[:, None] * d + side * smooth_noise(r, n, amp)[:, None]


def polyline(corners, r, amp, closed=True):
    pts = list(corners) + ([corners[0]] if closed else [])
    return np.concatenate([wobble(p, q, r, amp)[:-1] for p, q in zip(pts[:-1], pts[1:])] + [np.array([pts[-1]])])


def strokes(shape, r, U, V):
    """Hand-drawn marker polylines in face coordinates; the face spans [-U, U] x [-V, V]."""
    size = r.uniform(.25, .95) * min(U, V)  # half size of the mark: small dot-like marks up to face-filling ones
    centre = r.uniform(-1, 1, 2) * np.maximum([U - size, V - size], 0)
    t, amp = r.uniform(0, 2 * np.pi), .04 * size
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    at = lambda x, y: centre + R @ (size * np.array([x, y]))
    ring = lambda k, n, o=0.0: at(np.cos(o + 2 * np.pi * k / n), np.sin(o + 2 * np.pi * k / n)) + r.normal(0, .06 * size, 2)
    if shape == 'circle':  # not always closed, slightly elliptic
        a = np.linspace(0, r.uniform(1.85, 2.1) * np.pi, 28)
        rad, e = 1 + smooth_noise(r, 28, .07), r.uniform(.85, 1.15)
        return [np.array([at(x, y) for x, y in zip(rad * np.cos(a) * e, rad * np.sin(a) / e)])]
    if shape == 'cross':  # X or +, depending on the rotation
        return [wobble(at(-h * np.cos(a), -h * np.sin(a)), at(h * np.cos(a), h * np.sin(a)), r, amp)
                for a, h in ((0, r.uniform(.85, 1.15)), (np.pi / 2 + r.uniform(-.3, .3), r.uniform(.85, 1.15)))]
    if shape == 'line':  # a long line or a short minus
        h = r.uniform(.3, 1.0)
        return [wobble(at(-h, 0), at(h, 0), r, amp)]
    if shape == 'triangle':
        return [polyline([ring(k, 3) for k in range(3)], r, amp)]
    if shape == 'asterisk':  # annotation star: three crossing lines
        return [wobble(at(-np.cos(a), -np.sin(a)), at(np.cos(a), np.sin(a)), r, amp) for a in np.arange(3) * np.pi / 3]
    if shape == 'star5':  # five-pointed star drawn in one stroke
        return [polyline([ring(2 * k, 5) for k in range(5)], r, amp)]
    if shape == 'star6':  # six-pointed star: two triangles
        return [polyline([ring(k, 3, o) for k in range(3)], r, amp) for o in (0, np.pi / 3)]
    if shape == 'check':
        return [polyline([at(-.6, .05), at(-.15, -.5), at(.65, .6)], r, amp, closed=False)]
    if shape == 'zigzag':
        n = int(r.integers(4, 7))
        return [polyline([at(x, .35 * (-1) ** k) for k, x in enumerate(np.linspace(-1, 1, n))], r, amp, closed=False)]
    raise ValueError(f'unknown mark {shape}')


def up_face(brick):
    """Face that points up: half extents (U, V), normal, face-to-body point and direction maps."""
    d, L, W, H = brick.dims()
    if brick.pose == 'upright':  # on the stud side, surface defects also cover the stud tops
        studs = [brick.stud_xy(j) for j in range(brick.nx * brick.ny)]

        def point(u, v, eps=1e-4):
            on_stud = any(np.hypot(u - x, v - y) < d['stud_r'] for x, y in studs)
            return np.array([u, v, H / 2 + (d['stud_h'] if on_stud else 0) + eps])
        return L / 2, W / 2, np.array([0, 0, 1.0]), point, lambda du, dv: np.array([du, dv, 0.0])
    # lying on its side: the +y face points up
    return L / 2, H / 2, np.array([0, 1.0, 0]), lambda u, v, eps=1e-4: np.array([u, W / 2 + eps, v]), lambda du, dv: np.array([du, 0.0, dv])


def face_quat(normal, direction):
    direction = direction / np.linalg.norm(direction)
    return quat(np.c_[direction, np.cross(normal, direction), normal])


def contrasting(r, palette, rgb, min_dist):
    """A palette colour that differs visibly from the brick colour."""
    options = [p for p in palette if np.linalg.norm(np.subtract(p, rgb)) >= min_dist] or palette
    return np.array(options[int(r.integers(len(options)))], float)


def defect_geoms(brick, r, c):
    """Visual-only geoms of the brick's surface defect on the face that points up (body coordinates)."""
    d, (U, V, normal, point, axis) = SYSTEMS[brick.system], up_face(brick)
    kind, dc, base = brick.defect, c['defects'], np.array(brick.rgb)
    dark = float(base @ [.299, .587, .114]) < .22
    geoms = []
    if kind in ('circle', 'cross', 'mark'):
        width = float(np.exp(r.uniform(*np.log(dc['ink_width']))))  # absolute: fineliner to thick marker
        # nobody marks a black brick with a black marker: paint markers on dark bricks
        rgb = contrasting(r, dc['light_ink' if dark else 'ink'], base, 0) + r.uniform(-.03, .05)
        for line in strokes(brick.mark or kind, r, U * .94, V * .94):
            line = np.clip(line, [-U * .97, -V * .97], [U * .97, V * .97])
            for a, b in zip(line[:-1], line[1:]):
                n = max(1, int(np.ceil(np.linalg.norm(b - a) / (d['pitch'] * .06))))
                for k in range(n):
                    p, q = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
                    if np.linalg.norm(q - p) > 1e-6:
                        geoms.append(dict(type='box', size=[np.linalg.norm(q - p) / 2 + width * .3, width / 2, 5e-5],
                                          pos=point(*(p + q) / 2), quat=face_quat(normal, axis(*(q - p))), rgb=rgb))
    elif kind == 'tape':  # a strip of tape or a sticky dot; on the stud side it rests on the stud tops
        rgb = contrasting(r, dc['tape'], base, .35)
        top = brick.dims()[3] / 2 + d['stud_h'] + 2e-4
        on = (lambda u, v: np.array([u, v, top])) if brick.pose == 'upright' else (lambda u, v: point(u, v, 2e-4))
        if r.random() < .4:
            radius = min(d['pitch'] * r.uniform(.3, .6), .9 * min(U, V))
            centre = r.uniform(-1, 1, 2) * [U - radius, V - radius]
            geoms.append(dict(type='cylinder', size=[radius, 5e-5], pos=on(*centre), quat=face_quat(normal, axis(1.0, 0.0)), rgb=rgb))
        else:
            width = min(d['pitch'] * r.uniform(.6, 1.2), 1.6 * min(U, V))
            t = r.uniform(0, np.pi)
            dirn = np.array([np.cos(t), np.sin(t)])
            centre = r.uniform(-.4, .4, 2) * [U, V]
            reach = min((U - abs(centre[0])) / max(abs(dirn[0]), 1e-6), (V - abs(centre[1])) / max(abs(dirn[1]), 1e-6))
            half = min(r.uniform(.6, 1.0) * max(U, V), .95 * reach)  # the strip ends on the face, it does not hang off
            geoms.append(dict(type='box', size=[half, width / 2, 5e-5], pos=on(*centre), quat=face_quat(normal, axis(*dirn)), rgb=rgb))
    else:  # stain: dirt at one to three spots, blended into the plastic colour
        dirt = contrasting(r, dc['dirt'], base, .4)
        for _ in range(int(r.integers(1, 4))):
            spot, size, a = r.uniform(-.7, .7, 2) * [U, V], d['pitch'] * r.uniform(.15, .45), r.uniform(.45, .8)
            for _ in range(int(r.integers(3, 8))):
                uv = np.clip(spot + r.normal(0, .5, 2) * size, [-U * .95, -V * .95], [U * .95, V * .95])
                t = r.uniform(0, np.pi)
                geoms.append(dict(type='ellipsoid', size=[*(size * r.uniform(.3, .8, 2)), 5e-5],
                                  pos=point(*uv, 1.5e-4 + (2e-5 * len(geoms)) % 2e-4),  # staggered: no z-fighting
                                  quat=face_quat(normal, axis(np.cos(t), np.sin(t))),
                                  rgb=(base * (1 - a) + dirt * a) * r.uniform(.92, 1.08)))
    return geoms


def sample_clutter(r, c, rects):
    """Paper, notes, pens, coins, erasers and tape: things on a real table that are not bricks."""
    lo, hi = np.array(c['area'][0]) - .08, np.array(c['area'][1]) + .08
    items = []
    for _ in range(int(r.integers(c['clutter']['count'][0], c['clutter']['count'][1] + 1))):
        kind = pick(r, {'paper': 2, 'note': 1.5, 'pen': 1.5, 'coin': 1, 'eraser': 1, 'tape': .7})
        yaw = r.uniform(-np.pi, np.pi)
        if kind == 'paper':
            half, rgb, h = r.uniform([.04, .05], [.1, .14]), np.array([.95, .95, .92]) * r.uniform(.85, 1), .0002
        elif kind == 'note':
            half, rgb, h = np.full(2, .038), r.choice([[.98, .9, .35], [.98, .6, .7], [.6, .9, .6], [.55, .8, .95]]), .0003
        elif kind == 'pen':
            half, rgb, h = np.array([r.uniform(.06, .075), .005]), r.uniform(.05, .9, 3), .005
        elif kind == 'coin':
            half, rgb, h = np.full(2, r.uniform(.009, .013)), r.choice([[.75, .6, .3], [.7, .7, .72]]), .001
        elif kind == 'eraser':
            half, rgb, h = np.array([r.uniform(.02, .03), r.uniform(.01, .013)]), r.choice([[.95, .95, .95], [.95, .6, .65], [.3, .5, .9]]), .006
        else:
            half, rgb, h = np.full(2, r.uniform(.025, .04)), r.uniform(.3, .95, 3), r.uniform(.012, .02)
        for _ in range(30):
            xy = r.uniform(lo, hi)
            if kind in ('paper', 'note') or not any(rect_overlap((xy, half, yaw), o, .005) for o in rects):
                items.append(dict(kind=kind, xy=xy.tolist(), half=np.asarray(half, float).tolist(), yaw=float(yaw), rgb=np.asarray(rgb, float).tolist(), h=float(h)))
                if kind not in ('paper', 'note'):
                    rects.append((xy, half, yaw))
                break
    return items


def sample_scene(index, seed, c, textures):
    r = np.random.default_rng([seed, index])
    bins = []
    if r.random() < c['bins']['probability']:
        swap = r.random() < .5
        for sign in (-1, 1):
            kind = 'bowl' if r.random() < .5 else 'box'
            xy = np.array([r.uniform(.19, .27), sign * (-1 if swap else 1) * r.uniform(.15, .2)])
            half = np.array([.082, .059]) if kind == 'box' else np.full(2, .067)
            bins.append(dict(kind=kind, xy=xy.tolist(), half=half.tolist(), yaw=float(r.uniform(-.3, .3)),
                             rgb=list(c['bins']['colors'][int(r.integers(len(c['bins']['colors'])))]),
                             wall=float(r.uniform(.025, .05))))
    obstacles = [(np.array(o['xy']), np.array(o['half']), o['yaw']) for o in bins] + [(np.zeros(2), np.full(2, .07), 0.0)]
    bricks = sample_bricks(r, c, obstacles)
    rects = obstacles + [b.rect() for b in bricks]
    lights = []
    for k in range(int(r.integers(c['lights']['count'][0], c['lights']['count'][1] + 1))):
        pos = np.r_[r.uniform(-1, 1, 2) * c['lights']['offset'] + [.25, 0], r.uniform(*c['lights']['height'])]
        aim = np.r_[r.uniform([.05, -.25], [.45, .25]), 0]
        lights.append(dict(pos=pos.tolist(), dir=((aim - pos) / np.linalg.norm(aim - pos)).tolist(),
                           diffuse=(kelvin_rgb(r.uniform(*c['lights']['kelvin'])) * r.uniform(*c['lights']['diffuse'])).tolist(),
                           shadow=bool(k == 0 or r.random() < c['lights']['shadows'] * .5), directional=bool(r.random() < .25),
                           cutoff=float(r.uniform(*c['lights']['cutoff'])), exponent=float(r.uniform(1, 12))))
    t = c['table']
    table = dict(texture=str(textures[int(r.integers(len(textures)))]), tile=float(r.uniform(*t['tile'])),
                 tint=(r.uniform(.85, 1.0, 3) * r.uniform(.75, 1.0)).tolist(),
                 specular=float(r.uniform(*t['specular'])), reflectance=float(r.uniform(*t['reflectance'])))
    robot = dict(rgb=list(c['robot']['colors'][int(r.integers(len(c['robot']['colors'])))]),
                 random_pose=bool(r.random() < c['robot']['random_pose']))
    return dict(index=index, bricks=bricks, bins=bins, clutter=sample_clutter(r, c, rects), lights=lights,
                table=table, robot=robot, ambient=float(r.uniform(*c['lights']['ambient']))), r


# ----------------------------------------------------------------------------- MJCF

def scene_xml(scene, c, r):
    root = ET.parse(MENAGERIE).getroot()
    root.find('compiler').set('meshdir', str(MENAGERIE.parent / 'assets'))
    w, h, ss = c['image']['width'], c['image']['height'], c['image']['supersample']
    visual = root.find('visual') if root.find('visual') is not None else add(root, 'visual')
    add(visual, 'global', offwidth=w * ss, offheight=h * ss)
    add(visual, 'quality', shadowsize=int(os.environ.get('VISION_SHADOWSIZE', 8192)))  # smaller for software rendering
    add(visual, 'map', znear=.005, shadowclip=.6)
    add(root, 'statistic', extent=1, center='.24 0 .05')  # the big table would otherwise blur shadow maps and depth
    a = scene['ambient']
    add(visual, 'headlight', ambient=s([a] * 3), diffuse=s([r.uniform(0, .3)] * 3), specular=s([.1] * 3), active=1)
    asset, world = root.find('asset'), root.find('worldbody')
    for m in asset.findall('material'):  # printed parts of the arm (yellow in Menagerie)
        if m.get('rgba', '').startswith('1 0.82 0.12'):
            m.set('rgba', s([*scene['robot']['rgb'], 1]))
    t = scene['table']
    add(asset, 'texture', name='table_tex', type='2d', file=t['texture'])
    add(asset, 'material', name='table_mat', texture='table_tex', texuniform='true', texrepeat=s([1 / t['tile']] * 2),
        rgba=s([*t['tint'], 1]), specular=t['specular'], shininess=.3, reflectance=t['reflectance'])
    add(world, 'geom', name='table', type='box', pos='.24 0 -.02', size='1.2 1.2 .02', material='table_mat', contype=0, conaffinity=0)
    for k, light in enumerate(scene['lights']):
        add(world, 'light', name=f'light{k}', pos=s(light['pos']), dir=s(light['dir']), diffuse=s(light['diffuse']),
            specular=s([.3] * 3), castshadow=str(light['shadow']).lower(), directional=str(light['directional']).lower(),
            cutoff=light['cutoff'], exponent=light['exponent'])
    for k, b in enumerate(scene['bins']):
        body = add(world, 'body', name=f'bin{k}', pos=s([*b['xy'], 0]), quat=s(quat(rot_z(b['yaw']))))
        rgba, th = s([*b['rgb'], 1]), .004
        if b['kind'] == 'box':
            hx, hy = np.array(b['half'])
            add(body, 'geom', type='box', pos='0 0 .002', size=s([hx, hy, .002]), rgba=rgba, contype=0, conaffinity=0)
            for (px, py, sx, sy) in ((hx - th / 2, 0, th / 2, hy), (-hx + th / 2, 0, th / 2, hy), (0, hy - th / 2, hx, th / 2), (0, -hy + th / 2, hx, th / 2)):
                add(body, 'geom', type='box', pos=s([px, py, b['wall'] / 2]), size=s([sx, sy, b['wall'] / 2]), rgba=rgba, contype=0, conaffinity=0)
        else:
            rad = b['half'][0]
            add(body, 'geom', type='cylinder', pos='0 0 .002', size=s([rad, .002]), rgba=rgba, contype=0, conaffinity=0)
            for j in range(16):
                ang = 2 * np.pi * j / 16
                add(body, 'geom', type='box', pos=s([(rad - th / 2) * np.cos(ang), (rad - th / 2) * np.sin(ang), b['wall'] / 2]),
                    size=s([th / 2, rad * np.tan(np.pi / 16), b['wall'] / 2]), quat=s(quat(rot_z(ang))), rgba=rgba, contype=0, conaffinity=0)
    for k, o in enumerate(scene['clutter']):
        rgba, (hx, hy) = s([*o['rgb'], 1]), o['half']
        pose = dict(pos=s([*o['xy'], o['h'] / 2]), quat=s(quat(rot_z(o['yaw']))), contype=0, conaffinity=0)
        if o['kind'] == 'pen':
            add(world, 'geom', name=f'clutter{k}', type='capsule', size=s([hy, hx]), rgba=rgba,
                **{**pose, 'quat': s(quat(rot_z(o['yaw']) @ Rotation.from_euler('y', 90, degrees=True).as_matrix()))})
        elif o['kind'] in ('coin', 'tape'):
            add(world, 'geom', name=f'clutter{k}', type='cylinder', size=s([hx, o['h'] / 2]), rgba=rgba, **pose)
            if o['kind'] == 'tape':
                add(world, 'geom', name=f'clutter{k}_core', type='cylinder', size=s([hx * .6, o['h'] / 2 + 1e-4]),
                    rgba=s([*(np.array(o['rgb']) * .35), 1]), **pose)
        else:
            add(world, 'geom', name=f'clutter{k}', type='box', size=s([hx, hy, o['h'] / 2]), rgba=rgba, **pose)
    for b in scene['bricks']:
        add_brick(asset, world, b, r, c)
    for name in ('top', 'closeup'):
        add(world, 'camera', name=name, pos='.24 0 .7', quat='1 0 0 0', fovy=60)
    return ET.tostring(root, encoding='unicode')


def add_brick(asset, world, b, r, c):
    d, L, W, H = b.dims()
    t, sh = d['wall'], b.rgb
    mat = f'{b.name}_mat'
    add(asset, 'material', name=mat, rgba=s([*sh, 1]), specular=r.uniform(*c['bricks']['specular']), shininess=r.uniform(*c['bricks']['shininess']))
    body = add(world, 'body', name=b.name, pos=s([*b.xy, b.z]), quat=s(quat(b.pose_matrix())))

    def geom(name, **kw):
        add(body, 'geom', name=f'{b.name}_{name}', contype=0, conaffinity=0, **kw)
    dark = lambda f: s([*(np.array(sh) * f), 1])
    geom('top', type='box', size=s([L / 2, W / 2, t / 2]), pos=s([0, 0, H / 2 - t / 2]), material=mat)
    for k, sign in enumerate((-1, 1)):
        geom(f'wallx{k}', type='box', size=s([t / 2, W / 2, (H - t) / 2]), pos=s([sign * (L / 2 - t / 2), 0, -t / 2]), material=mat)
        geom(f'wally{k}', type='box', size=s([L / 2 - t, t / 2, (H - t) / 2]), pos=s([0, sign * (W / 2 - t / 2), -t / 2]), material=mat)
    radius = d['tube'] if b.ny == 2 else d['post']
    for k in range(b.nx - 1):  # hollow underside: tubes between the stud rows
        x = (k - (b.nx - 2) / 2) * d['pitch']
        geom(f'tube{k}', type='cylinder', size=s([radius, (H - t) / 2]), pos=s([x, 0, -t / 2]), material=mat)
        if b.ny == 2:
            geom(f'tubehole{k}', type='cylinder', size=s([radius * .75, 5e-5]), pos=s([x, 0, -H / 2 - 6e-5]), rgba=dark(.3))
    for j in range(b.nx * b.ny):
        x, y = b.stud_xy(j)
        geom(f'stud{j}', type='cylinder', size=s([d['stud_r'], d['stud_h'] / 2]), pos=s([x, y, H / 2 + d['stud_h'] / 2]), material=mat)
        if b.system == 'duplo':  # Duplo studs are hollow
            geom(f'hole{j}', type='cylinder', size=s([d['stud_r'] * .62, 5e-5]), pos=s([x, y, H / 2 + d['stud_h'] + 5e-5]), rgba=dark(.35))
    if b.defect != 'good':
        for k, g in enumerate(defect_geoms(b, r, c)):
            geom(f'anom{k}', type=g['type'], size=s(g['size']), pos=s(g['pos']), quat=s(g['quat']), rgba=s([*np.clip(g['rgb'], 0, 1), 1]))


# ----------------------------------------------------------------------------- textures and sensor

def blob(r, n, sigma):
    """Periodic smooth noise with unit std (Gaussian filter in the Fourier domain), so tiles have no seams."""
    f = np.fft.fftfreq(n)
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (f[:, None] ** 2 + f[None, :] ** 2))
    x = np.fft.ifft2(np.fft.fft2(r.normal(0, 1, (n, n))) * g).real
    return (x / x.std()).astype(np.float32)


def make_texture(kind, r, n=512):
    y, x = np.mgrid[:n, :n].astype(np.float32) / n
    if kind == 'wood':
        base = np.array([[.72, .55, .36], [.55, .38, .22], [.85, .72, .55], [.35, .22, .13]][int(r.integers(4))])
        v = .88 + .08 * np.sin(2 * np.pi * (y * int(r.integers(8, 25)) + .4 * blob(r, n, 40))) + .03 * blob(r, n, 1.2)
        img = base * v[..., None]
    elif kind == 'mat':  # cutting mat with grid lines
        base = np.array([[.12, .35, .2], [.15, .15, .17], [.2, .3, .5], [.45, .45, .47]][int(r.integers(4))])
        grid = (np.minimum(x * 8 % 1, y * 8 % 1) < .012) * .25
        img = base * (1 + .03 * blob(r, n, 2))[..., None] + grid[..., None]
    elif kind == 'fabric':
        base = r.uniform(.15, .75) * (1 + r.uniform(-.3, .3, 3))
        k = 2 * np.pi * int(r.integers(60, 110))
        img = base * (1 + .08 * np.sin(x * k) * np.sin(y * k) + .05 * blob(r, n, 3))[..., None]
    else:  # laminate, dark folder, paper: smooth multi-scale noise on a mostly neutral base colour
        base = {'folder': r.uniform(.03, .14) * np.ones(3) + r.uniform(0, .04, 3),
                'paper': r.uniform(.8, .97) * np.ones(3)}.get(kind, r.uniform(.12, .85) * (1 + r.uniform(-.3, .3, 3)))
        img = base * (1 + sum(a * blob(r, n, sg) for sg, a in ((1.5, .015), (12, .03), (60, .05))))[..., None]
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def sensor(img, r, c):
    """Camera pipeline: gamma, exposure, white balance, vignetting, blur, noise and JPEG."""
    x = (img.astype(np.float32) / 255) ** r.uniform(*c['gamma'])
    x *= np.clip(r.uniform(*c['auto_exposure']) / max(float(x.mean()), 1e-3), .5, 4)  # cameras auto-expose
    x *= r.uniform(*c['exposure']) * (1 + r.uniform(-c['white_balance'], c['white_balance'], 3))
    h, w = x.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    x *= (1 - r.uniform(*c['vignette']) * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / 2)[..., None]
    if r.random() < c['blur']['probability']:
        x = cv2.GaussianBlur(x, (0, 0), r.uniform(*c['blur']['sigma']))
    if r.random() < c['motion']['probability']:
        n = int(r.integers(*c['motion']['length']))
        k = np.zeros((n, n), np.float32)
        k[n // 2] = 1
        k = cv2.warpAffine(k, cv2.getRotationMatrix2D((n / 2 - .5, n / 2 - .5), r.uniform(0, 180), 1), (n, n))
        x = cv2.filter2D(x, -1, k / max(k.sum(), 1e-6))
    x = x + r.normal(0, r.uniform(*c['noise']) / 255, x.shape).astype(np.float32)
    x = np.clip(x * 255, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode('.jpg', x[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(r.integers(*c['jpeg']))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]


# ----------------------------------------------------------------------------- rendering

def look_at(eye, target, roll):
    z = np.asarray(eye, float) - np.asarray(target, float)
    z /= np.linalg.norm(z)
    up = np.array([np.cos(roll), np.sin(roll), 0.0])
    if abs(up @ z) > .95:
        up = np.array([0, 0, 1.0])
    y = up - (up @ z) * z
    y /= np.linalg.norm(y)
    return quat(np.c_[np.cross(y, z), y, z])  # camera looks along -z, image up is +y


def set_camera(m, d, name, eye, target, roll, fovy):
    cid = m.camera(name).id
    m.cam_pos[cid], m.cam_quat[cid], m.cam_fovy[cid] = eye, look_at(eye, target, roll), fovy
    mj.mj_forward(m, d)
    return dict(pos=np.round(eye, 5).tolist(), quat=np.round(m.cam_quat[cid], 5).tolist(), fovy=round(float(fovy), 2))


def render(renderer, d, name, option, ss, size):
    renderer.update_scene(d, camera=name, scene_option=option)
    rgb = cv2.resize(renderer.render(), size, interpolation=cv2.INTER_AREA)
    renderer.enable_segmentation_rendering()
    try:
        seg = renderer.render()[ss // 2::ss, ss // 2::ss]
    finally:
        renderer.disable_segmentation_rendering()
    return rgb, seg


def instance_maps(m, seg):
    """Per pixel: brick index or -1, whether it shows a defect decal, and receptacle index or -1."""
    brick_of, anom, bin_of = np.full(m.ngeom, -1), np.zeros(m.ngeom, bool), np.full(m.ngeom, -1)
    for g in range(m.ngeom):
        name, body = m.geom(g).name, m.body(int(m.geom_bodyid[g])).name
        if name.startswith('brick'):
            brick_of[g], anom[g] = int(name[5:name.index('_')]), '_anom' in name
        elif body.startswith('bin'):
            bin_of[g] = int(body[3:])
    valid = (seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 0)
    ids = np.where(valid, seg[..., 0], 0)
    return np.where(valid, brick_of[ids], -1), valid & anom[ids], np.where(valid, bin_of[ids], -1)


def yolo_labels(bid, n, binid=None, nbins=0, min_pixels=15):
    """YOLO-seg polygons for every brick (class 0) and receptacle (class 1) with enough visible pixels."""
    h, w = bid.shape
    lines, boxes = [], {}
    for cls, ids, count in ((0, bid, n), (1, binid, nbins)):
        for i in range(count):
            mask = (ids == i).astype(np.uint8)
            if mask.sum() < min_pixels:
                continue
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            poly = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 1.0, True).reshape(-1, 2)
            if len(poly) < 3:
                continue
            if cls == 0:
                ys, xs = np.nonzero(mask)
                boxes[i] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, int(mask.sum())]
            lines.append(f'{cls} ' + ' '.join(f'{px / w:.5f} {py / h:.5f}' for px, py in poly))
    return lines, boxes


def split_of(index, c):
    u = np.random.default_rng([index, 7]).random()
    return 'test' if u < c['split']['test'] else 'val' if u < c['split']['test'] + c['split']['val'] else 'train'


def robot_pose(m, d, r, random_pose, home):
    jids = [m.joint(n).id for n in JOINTS]
    for _ in range(30):
        q = r.uniform(*m.jnt_range[jids].T * .8) if random_pose else np.asarray(home) + r.normal(0, .12, 6)
        d.qpos[m.jnt_qposadr[jids]] = np.clip(q, *m.jnt_range[jids].T)
        mj.mj_forward(m, d)
        if d.xpos[2:, 2].min() > .045 and d.xpos[2:, 2].max() < .4:  # above the bricks, below the camera
            break
    return np.round(d.qpos[m.jnt_qposadr[jids]], 4).tolist()


def generate_scene(job):
    index, seed, out, textures = job
    c = config('vision_sim.yaml')
    scene, r = sample_scene(index, seed, c, textures)
    split, stem = split_of(index, c), f's{index:05d}'
    w, h, ss = c['image']['width'], c['image']['height'], c['image']['supersample']
    m = mj.MjModel.from_xml_string(scene_xml(scene, c, r))
    m.vis.quality.offsamples = 0  # exact segmentation IDs; RGB is supersampled instead
    d = mj.MjData(m)
    bricks = scene['bricks']
    meta = dict(scene=index, split=split, bricks=[asdict(b) for b in bricks], bins=scene['bins'], clutter=scene['clutter'],
                lights=scene['lights'], table=scene['table'], robot=dict(scene['robot'], qpos=robot_pose(m, d, r, scene['robot']['random_pose'], config()['robot']['home'])), images=[])
    renderer = mj.Renderer(m, h * ss, w * ss)
    show_robot, hide_robot = mj.MjvOption(), mj.MjvOption()
    hide_robot.geomgroup[1] = hide_robot.geomgroup[2] = 0  # the arm carries the wrist camera
    out = Path(out)
    try:
        tc = c['cameras']['top']
        lo, hi = np.array(c['area'][0]), np.array(c['area'][1])
        centre = (lo + hi) / 2 + r.uniform(-tc['xy_jitter'], tc['xy_jitter'], 2)
        eye = np.r_[centre, r.uniform(*tc['height'])]
        target = np.r_[centre + eye[2] * np.tan(np.deg2rad(r.uniform(-tc['tilt'], tc['tilt'], 2))), 0]
        cam = set_camera(m, d, 'top', eye, target, r.uniform(-np.pi, np.pi), r.uniform(*tc['fovy']))
        rgb, seg = render(renderer, d, 'top', show_robot, ss, (w, h))
        bid, _, binid = instance_maps(m, seg)
        lines, boxes = yolo_labels(bid, len(bricks), binid, len(scene['bins']))
        write_detection(out, split, f'{stem}_top', sensor(rgb, r, c['sensor']), lines)
        meta['images'].append(dict(file=f'{stem}_top.jpg', view='top', camera=cam, boxes=boxes))

        wc, cc = c['cameras']['wrist'], c['closeups']
        free = [i for i, b in enumerate(bricks) if not b.covered]
        for i in r.permutation(free)[:cc['per_scene']]:
            b = bricks[int(i)]
            fovy = r.uniform(*wc['fovy'])
            view = 2 * np.tan(np.deg2rad(fovy) / 2)
            extent = 2 * np.abs(b.rect()[1]).max()
            dist = extent / (r.uniform(*wc['fill']) * view)
            target = np.r_[b.rect()[0], b.top() if b.pose == 'upright' else b.z] + np.r_[r.uniform(-1, 1, 2) * wc['aim'] * dist * view / 2, 0]
            tilt, azimuth = np.deg2rad(r.uniform(0, wc['tilt'])), r.uniform(0, 2 * np.pi)
            eye = target + dist * np.array([np.sin(tilt) * np.cos(azimuth), np.sin(tilt) * np.sin(azimuth), np.cos(tilt)])
            cam = set_camera(m, d, 'closeup', eye, target, r.uniform(-np.pi, np.pi), fovy)
            rgb, seg = render(renderer, d, 'closeup', hide_robot, ss, (w, h))
            bid, anom, binid = instance_maps(m, seg)
            photo = sensor(rgb, r, c['sensor'])
            name = f'{stem}_b{int(i)}'
            pixels = int((anom & (bid == i)).sum())  # visible defect pixels of this brick
            label = b.defect if b.defect == 'good' or pixels >= c['defects']['min_pixels'] else None
            record = dict(file=f'{name}.jpg', view='closeup', brick=int(i), camera=cam, label=label, defect_pixels=pixels)
            crop, window = closeup_crop(photo, bid == i, r, cc)
            if window is not None and (anom & (bid != i))[window].sum() >= c['defects']['min_pixels']:
                crop = None  # a neighbour's defect reaches into the crop: ambiguous label
            if crop is not None and label is not None:
                folder = out / 'inspect' / split / label
                folder.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(folder / f'{name}.jpg'), crop[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                record['crop'] = f'inspect/{split}/{label}/{name}.jpg'
            if r.random() < cc['detect_fraction']:
                lines, boxes = yolo_labels(bid, len(bricks), binid, len(scene['bins']))
                write_detection(out, split, name, photo, lines)
                record['boxes'] = boxes
            meta['images'].append(record)
    finally:
        renderer.close()
    (out / 'meta' / split).mkdir(parents=True, exist_ok=True)
    (out / 'meta' / split / f'{stem}.json').write_text(json.dumps(meta, default=lambda o: np.asarray(o).tolist()))
    return split, [im.get('label') for im in meta['images'] if 'crop' in im]


def closeup_crop(img, mask, r, cc):
    """Square crop around the brick, like the runtime crop around a detector box (with its slack)."""
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    if len(xs) < 200 or xs.min() == 0 or ys.min() == 0 or xs.max() == w - 1 or ys.max() == h - 1:
        return None, None
    side = int(min(max(xs.max() - xs.min(), ys.max() - ys.min()) * r.uniform(*cc['margin']), h, w))
    cx, cy = (xs.min() + xs.max()) / 2 + r.uniform(-1, 1) * cc['jitter'] * side, (ys.min() + ys.max()) / 2 + r.uniform(-1, 1) * cc['jitter'] * side
    x0, y0 = int(np.clip(cx - side / 2, 0, w - side)), int(np.clip(cy - side / 2, 0, h - side))
    window = np.s_[y0:y0 + side, x0:x0 + side]
    return cv2.resize(img[window], (cc['size'], cc['size']), interpolation=cv2.INTER_AREA), window


def write_detection(out, split, name, img, lines):
    for sub in ('images', 'labels'):
        (out / 'detect' / split / sub).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / 'detect' / split / 'images' / f'{name}.jpg'), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    (out / 'detect' / split / 'labels' / f'{name}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))


def preview(out, n=8):
    """Contact sheet: overhead images with label outlines, then close-ups per class."""
    rows = []
    tops = sorted((out / 'detect').glob('*/images/*_top.jpg'))[:n]
    for p in tops:
        img = cv2.imread(str(p))
        for line in (p.parent.parent / 'labels' / (p.stem + '.txt')).read_text().split('\n'):
            if line:
                pts = (np.array(line.split()[1:], float).reshape(-1, 2) * img.shape[1::-1]).astype(np.int32)
                cv2.polylines(img, [pts], True, (0, 255, 0), 1)
        rows.append(cv2.resize(img, (320, 240)))
    sheet = [np.hstack(rows[k:k + 4]) for k in range(0, len(rows) - len(rows) % 4, 4)]
    for label in CLASSES:
        crops = sorted((out / 'inspect').glob(f'*/{label}/*.jpg'))[:8]
        tiles = [cv2.putText(cv2.resize(cv2.imread(str(p)), (160, 160)), label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 255), 1) for p in crops]
        if tiles:
            sheet.append(np.hstack(tiles + [np.zeros((160, 160, 3), np.uint8)] * (8 - len(tiles))))
    if sheet:
        cv2.imwrite(str(out / 'preview.jpg'), np.vstack(sheet))


def make_textures(out, seed, n=48):
    """The pool of table textures, identical for a given seed on every machine."""
    c = config('vision_sim.yaml')
    (Path(out) / 'textures').mkdir(parents=True, exist_ok=True)
    r, paths = np.random.default_rng([seed, 99]), []
    for k in range(n):
        path = Path(out) / 'textures' / f'table{k:02d}.png'
        img = make_texture(c['table']['kinds'][k % len(c['table']['kinds'])], r)
        if not path.exists():
            cv2.imwrite(str(path), img[..., ::-1])
        paths.append(str(path))
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default='datasets/vision_sim')
    p.add_argument('--scenes', type=int, default=600)
    p.add_argument('--start', type=int, default=0, help='first scene index (to extend a dataset)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    if not MENAGERIE.is_file():
        raise SystemExit(f'{MENAGERIE} missing: run python assets/so101/fetch.py')
    out = Path(a.out).resolve()
    textures = make_textures(out, a.seed)
    jobs = [(i, a.seed, str(out), textures) for i in range(a.start, a.start + a.scenes)]
    counts = {}
    with get_context('spawn').Pool(a.workers) as pool:
        for k, (split, labels) in enumerate(pool.imap_unordered(generate_scene, jobs, chunksize=4), 1):
            for label in labels:
                counts.setdefault(split, {}).setdefault(label, 0)
                counts[split][label] += 1
            if k % 50 == 0 or k == len(jobs):
                print(f'{k}/{len(jobs)} scenes', flush=True)
    (out / 'detect' / 'data.yaml').write_text(f'path: {out / "detect"}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n  0: brick\n  1: bin\n')
    summary = {split: {'detect_images': len(list((out / 'detect' / split / 'images').glob('*.jpg'))),
                       'closeups': dict(sorted(counts.get(split, {}).items()))} for split in ('train', 'val', 'test')}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    preview(out)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
