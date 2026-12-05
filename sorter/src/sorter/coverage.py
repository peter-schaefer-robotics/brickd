"""Coverage oracle (evaluation only): which faces of a brick a camera view really shows.

For each of the six faces, points on a grid are projected into the camera. A point counts as seen when it faces the
camera (incidence under 75 degrees), lies in the image, and the rendered depth and segmentation at its pixel belong
to the brick itself (not the jaws, the arm or another brick). The bottom face of a hollow brick is the ceiling of
its underside, where its marks are drawn. Uses the true brick pose, so it measures the protocol; the sorter itself
never sees it.
"""
import mujoco as mj
import numpy as np

from src.sorter.scenes import FACES, NORMALS, WALL

GRID = 9            # points per face side
MAX_INCIDENCE = 75  # degrees; flatter views show a sliver


def face_points(env, brick, face):
    """Grid points (body frame) on one face, just outside the surface, inside a 1.5 mm margin."""
    hx, hy, hz_full = np.asarray(brick.size, float) / 2
    shell_top, shell_bottom = hz_full - .0047, -hz_full  # box bricks: studs above the shell
    if brick.kind.startswith(('slope', 'curved')):
        shell_top = hz_full
    m = .0015
    a, b = np.meshgrid(np.linspace(-1, 1, GRID), np.linspace(-1, 1, GRID))
    a, b = a.ravel(), b.ravel()
    zc, zh = (shell_top + shell_bottom) / 2, (shell_top - shell_bottom) / 2 - m
    if face == 'top':  # the surface between the studs (marks run there; a point under a stud cannot be seen)
        pts = np.c_[a * (hx - m), b * (hy - m), np.full_like(a, shell_top + .0003)]
        mdl = env.model
        studs = [g for g in range(mdl.ngeom) if mdl.geom(g).name.startswith(brick.name + '_stud')]
        for g in studs:
            pts = pts[np.linalg.norm(pts[:, :2] - mdl.geom_pos[g][:2], axis=1) > mdl.geom_size[g][0] + .0005]
        return pts
    if face == 'bottom':  # the ceiling of the hollow underside
        return np.c_[a * (hx - WALL - m), b * (hy - WALL - m), np.full_like(a, shell_top - WALL - .0003)]
    sign = 1 if face[0] == '+' else -1
    if face[1] == 'x':
        return np.c_[np.full_like(a, sign * (hx + .0003)), a * (hy - m), zc + b * zh]
    return np.c_[a * (hx - m), np.full_like(a, sign * (hy + .0003)), zc + b * zh]


def view_coverage(env, brick, camera):
    """{face: (seen fraction, median incidence in degrees, fraction hidden by the arm)} for one camera image."""
    m = env.model
    _, depth, seg, K, T = env.camera(camera, noise=False)
    h, w = depth.shape
    R, p = env.data.body(brick.name).xmat.reshape(3, 3), env.data.body(brick.name).xpos
    body = m.body(brick.name).id
    robot_root = m.body('base').id
    valid = (seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 0)
    geom_body = np.where(valid, m.geom_bodyid[np.where(valid, seg[..., 0], 0)], -1)
    out = {}
    for face in FACES:
        pts = p + face_points(env, brick, face) @ R.T
        normal = R @ np.array(NORMALS[face], float)
        cam = T[:3, :3].T @ (pts - T[:3, 3]).T  # optical frame: z forward
        z = cam[2]
        ray = pts - T[:3, 3]
        inc = np.degrees(np.arccos(np.clip(-(ray @ normal) / np.linalg.norm(ray, axis=1), -1, 1)))
        u = np.round(K[0, 0] * cam[0] / np.maximum(z, 1e-6) + K[0, 2]).astype(int)
        v = np.round(K[1, 1] * cam[1] / np.maximum(z, 1e-6) + K[1, 2]).astype(int)
        inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h) & (inc < MAX_INCIDENCE)
        seen = np.zeros(len(pts), bool)
        arm = np.zeros(len(pts), bool)
        for i in np.nonzero(inside)[0]:
            gb = geom_body[v[i], u[i]]
            if gb == body and abs(depth[v[i], u[i]] - z[i]) < .002:
                seen[i] = True
            elif gb >= 0 and m.body_rootid[gb] == robot_root:
                arm[i] = True
        facing = inc < MAX_INCIDENCE
        out[face] = (float(seen.mean()), float(np.median(inc[seen])) if seen.any() else 90.,
                     float(arm[facing].mean()) if facing.any() else 0.)
    return out


def merge(total, view):
    """Best per face over the views so far: highest seen fraction, with its incidence; jaw share of that view."""
    for face, (seen, inc, arm) in view.items():
        if face not in total or seen > total[face][0]:
            total[face] = (seen, inc, arm)
    return total
