"""The sorter on a real SO-101: a kinematic mirror of the arm, real cameras, the same Sorter.

The sorter (src/sorter/pipeline.py) was written against the simulator's SceneEnv. It uses only this from it:
- joints: positions, velocities, limits, the control rate, and motion commands. env.q, env.data.qvel,
  env.limits and env.fps; env.step is called through the IK teacher's tick.
- forward kinematics: the gripper site's position and orientation, the station camera's position. env.xyz,
  env.data.site_xpos/site_xmat, env.data.cam_xpos; IK uses env.model/env.data.
- cameras: env.camera(name) -> rgb, depth, segmentation, intrinsics K, pose T (base_from_optical). The
  segmentation serves only to find the arm's own pixels (pipeline.robot_mask), which it paints out.

RealEnv provides exactly that from a joint driver and a set of cameras:
- **The mirror.** A MuJoCo model of the same scene, never stepped, follows the arm. Every control tick the
  measured joint positions go into it, so forward kinematics, IK and the wrist camera's pose come from the same
  code as in the simulation.
- **Fixed cameras** take the poses and intrinsics of the ChArUco calibration (configs/site_cameras.yaml;
  src/sorter/calibrate.py). The mirror's cameras are moved there, so its segmentation render says where the arm
  is in each real image: that is the jaw mask.
- **Depth** comes from the camera set (the D415, aligned to colour). Cameras without depth return zeros; the
  sorter reads only the top camera's.
- **No ground truth:** run the sorter with sorter.run([]). Pushing crowded bricks apart needs it, so that step
  is skipped.
- **The held brick hides part of the jaws** from the station camera, and the mirror has no held brick. So its
  mask also covers the jaws behind the brick, and the sorter paints over up to two thirds of the brick's pixels
  (IoU with the true arm mask 0.68 at the station).
  - Through the runner, 6 of 12 bricks went right on three scenes; with exact masks the simulation got 10.
  - RealEnv.holding can draw the held brick, as a box from the grasp, as an occluder. With the exact brick pose
    that leaves the brick alone (IoU 0.95). From the sorter's estimate the box sits a few mm off and leaves jaw
    pieces in view, which did worse (4 of 12), so it is off by default.
  - The detector's mask on the unpainted image does not help: it takes brick and jaws as one blob.
  - Open: segment the held brick in the station view (a model trained on unpainted renders), or stop painting at
    the station and refit PatchCore (and fine-tune the classifier) on crops with the jaws in view.

Interfaces:
- a driver has read() -> the six joint positions in radians, in the lab's order (src.common.JOINTS), and
  send(q) with the same units;
- a camera set has read(name) -> (rgb uint8 HxWx3, depth in metres HxW or None).

SimDriver and SimCameras let a second simulated scene play the real arm and cameras. That is the test below:
the whole runner, mirror masks included, without hardware.
On the real setup, a driver wraps the arm's own interface (LeRobot's SO-101 follower, or another robot protocol;
the lab's src/control/robot_interface.py adapts the latter). Write it, and OpenCVCameras' RealSense part, for the
real setup: neither is tested here.

    python -m src.sorter.real --seed 98002            # the simulation plays the real arm and cameras
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

if sys.platform == 'darwin':
    os.environ.setdefault('MUJOCO_GL', 'cgl')

import mujoco as mj
import numpy as np

from src.sorter.scenes import SceneEnv


class SimDriver:
    """A simulated scene as the arm: send() runs one control tick of its physics."""

    def __init__(self, world):
        self.world = world

    def read(self):
        return self.world.q

    def send(self, q):
        self.world.step(np.asarray(q, np.float32), observe=False)


class SimCameras:
    """A simulated scene's cameras as the real ones (no segmentation; depth only where the kit has it)."""

    def __init__(self, world, depth=('top',)):
        self.world, self.depth = world, depth

    def read(self, name):
        rgb, depth, _, _, _ = self.world.camera(name, noise=False)
        return rgb, (depth if name in self.depth else None)


class OpenCVCameras:
    """The kit's cameras: OpenCV devices, and a RealSense for device 'realsense:<serial>' (colour with aligned depth).
    Untested sketch for the real setup; settings as in configs/site.yaml."""

    def __init__(self, cameras):
        import cv2
        self.cv2, self.caps, self.rs = cv2, {}, {}
        for name, c in cameras.items():
            device = str(c.get('device', ''))
            if device.startswith('realsense'):
                import pyrealsense2 as rs
                pipe, conf = rs.pipeline(), rs.config()
                serial = device.split(':', 1)[1] if ':' in device else ''
                if serial:
                    conf.enable_device(serial)
                conf.enable_stream(rs.stream.color, c['width'], c['height'], rs.format.rgb8, c.get('fps', 30))
                conf.enable_stream(rs.stream.depth, c['width'], c['height'], rs.format.z16, c.get('fps', 30))
                profile = pipe.start(conf)
                scale = profile.get_device().first_depth_sensor().get_depth_scale()
                self.rs[name] = (pipe, rs.align(rs.stream.color), scale)
            else:
                cap = cv2.VideoCapture(int(device) if device.isdigit() else device)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, c['width'])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c['height'])
                self.caps[name] = cap

    def read(self, name):
        if name in self.rs:
            pipe, align, scale = self.rs[name]
            frames = align.process(pipe.wait_for_frames())
            rgb = np.asanyarray(frames.get_color_frame().get_data()).copy()
            depth = np.asanyarray(frames.get_depth_frame().get_data()).astype(np.float32) * scale
            return rgb, depth
        ok, bgr = self.caps[name].read()
        if not ok:
            raise RuntimeError(f'camera {name} gives no picture')
        return bgr[..., ::-1].copy(), None


def held_box(site_pos, site_rot, size, held):
    """The held brick as a box (centre, rotation, half sizes) from the grasp, as the sorter sees it
    (anomaly.held_faces): tool axis site x (down), the long side along site y, the jaws closing along site z.
    size: the brick's measured (long, short, height); held: (height, distance from its top to the gripper frame)."""
    tool, along, across = site_rot[:, 0], site_rot[:, 1], site_rot[:, 2]
    long, short, height = size
    return site_pos + tool * (height / 2 - held[1]), np.c_[tool, along, across], np.array([height, long, short]) / 2


def set_camera(model, name, T, K, height):
    """Put a fixed camera of the mirror at a calibrated pose (base_from_optical) with the calibrated focal length."""
    cam = model.camera(name).id
    quat = np.zeros(4)
    mj.mju_mat2Quat(quat, (T[:3, :3] @ np.diag([1, -1, -1])).ravel())  # optical -> MuJoCo camera frame
    model.cam_pos[cam], model.cam_quat[cam] = T[:3, 3], quat
    model.cam_fovy[cam] = np.degrees(2 * np.arctan(height / 2 / K[1, 1]))


class RealEnv:
    """SceneEnv's interface for the sorter, on a real arm and real cameras (see the module docstring)."""

    ground_truth = False
    offset = deadzone = applied = None  # no simulated servo errors to compensate (IK teacher)
    holding = None  # callable -> held_box(...) or None: the held brick hides part of the jaws from the cameras

    def __init__(self, driver, cameras, poses, intrinsics, cfg=None, realtime=True, fixed=('top', 'inspect')):
        """poses: fixed camera -> base_from_optical; intrinsics: camera -> (K 3x3, (height, width)), every camera
        the sorter reads (top, inspect, wrist)."""
        self.driver, self.cameras, self.realtime = driver, cameras, realtime
        self.poses, self.intrinsics, self.fixed = dict(poses), dict(intrinsics), tuple(fixed)
        self.mirror = SceneEnv(cfg=copy.deepcopy(cfg) if cfg else None, dr_profile='nominal', wrist_color_mode='rgb',
                               cameras=('wrist',))
        self.mirror.reset(seed=0, options={'task': 0, 'brick_count': 1})  # its one brick never moves and is no mask
        m = self.mirror.model
        sizes = [hw for _, hw in self.intrinsics.values()]
        m.vis.global_.offheight = max([m.vis.global_.offheight] + [h for h, _ in sizes])  # renders at the real size
        m.vis.global_.offwidth = max([m.vis.global_.offwidth] + [w for _, w in sizes])
        for name in self.fixed:
            K, (h, w) = self.intrinsics[name]
            set_camera(m, name, self.poses[name], K, h)
        for name, (K, (h, w)) in self.intrinsics.items():
            if name not in self.fixed:  # the wrist camera rides on the arm: only its focal length is set
                m.cam_fovy[m.camera(name).id] = np.degrees(2 * np.arctan(h / 2 / K[1, 1]))
        self.renderers = {}
        q = np.asarray(self.driver.read(), float)
        self.mirror.data.qpos[self.mirror.qidx] = q
        self.mirror.data.qvel[:] = 0
        mj.mj_forward(m, self.mirror.data)
        self.next_tick = time.monotonic()

    def __getattr__(self, name):  # model, data, site, qidx, vidx, limits, cfg, fps, q, xyz, rnd ... from the mirror
        return getattr(self.mirror, name)

    @property
    def q(self):
        return self.mirror.q

    @property
    def xyz(self):
        return self.mirror.xyz

    def step(self, action, *, observe=True):
        target = np.clip(np.asarray(action, float), *self.mirror.limits.T)
        self.driver.send(target)
        if self.realtime:  # hold the control rate the motions were planned for
            self.next_tick += 1 / self.mirror.fps
            wait = self.next_tick - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                self.next_tick = time.monotonic()
        d = self.mirror.data
        before = d.qpos[self.mirror.qidx].copy()
        d.qpos[self.mirror.qidx] = np.asarray(self.driver.read(), float)
        d.qvel[self.mirror.vidx] = (d.qpos[self.mirror.qidx] - before) * self.mirror.fps
        d.time += 1 / self.mirror.fps
        self.mirror.frame += 1
        mj.mj_forward(self.mirror.model, d)
        return (self.observe() if observe else {}), 0., False, False, {'time': d.time, 'xyz': self.xyz}

    def mask_render(self, name):
        """The mirror's segmentation from a camera, at that camera's resolution and principal point."""
        K, (h, w) = self.intrinsics[name]
        if (h, w) not in self.renderers:
            self.renderers[h, w] = mj.Renderer(self.mirror.model, height=h, width=w)
        r = self.renderers[h, w]
        r.update_scene(self.mirror.data, camera=name)
        box = self.holding() if self.holding else None
        if box is not None and r.scene.ngeom < r.scene.maxgeom:
            # the held brick as an occluder: jaw pixels it covers are brick pixels in the real image, not arm
            # (without it the mask covered two thirds of a held brick in the station camera)
            centre, R, half = box
            g = r.scene.geoms[r.scene.ngeom]
            mj.mjv_initGeom(g, int(mj.mjtGeom.mjGEOM_BOX), np.asarray(half, float), np.asarray(centre, float),
                            np.asarray(R, float).ravel(), np.ones(4, np.float32))
            g.segid = r.scene.ngeom
            r.scene.ngeom += 1
        r.enable_segmentation_rendering()
        try:
            seg = r.render().copy()
        finally:
            r.disable_segmentation_rendering()
        dx, dy = int(round(K[0, 2] - (w - 1) / 2)), int(round(K[1, 2] - (h - 1) / 2))
        if dx or dy:  # MuJoCo renders about the image centre; the real principal point may sit a few px off
            out = np.full_like(seg, -1)
            ys, xs = slice(max(dy, 0), h + min(dy, 0)), slice(max(dx, 0), w + min(dx, 0))
            out[ys, xs] = seg[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]
            seg = out
        return seg

    def camera(self, name='top', noise=True):
        rgb, depth = self.cameras.read(name)
        K, (h, w) = self.intrinsics[name]
        if name in self.fixed:
            T = self.poses[name]
        else:  # on the arm: its pose from the mirror's forward kinematics
            _, T = self.mirror.camera_calibration(name)
        if depth is None:
            depth = np.zeros(rgb.shape[:2], np.float32)
        return rgb, depth, self.mask_render(name), np.asarray(K, float), T

    def camera_calibration(self, name='top'):
        K, _ = self.intrinsics[name]
        return np.asarray(K, float), (self.poses[name] if name in self.fixed else self.mirror.camera_calibration(name)[1])

    def observe(self, *, top_capture=None):
        rgb, depth, _, K, T = self.camera('top')
        obs = {'observation.state': self.mirror.q.astype(np.float32), 'observation.images.top': rgb,
               'top_depth': depth, 'top_K': K, 'top_T': T}
        if 'wrist' in self.intrinsics:
            obs['observation.images.wrist'] = self.cameras.read('wrist')[0]
        return obs

    def brick_position(self, name):
        raise RuntimeError('no ground truth on the real arm (run the sorter with sorter.run([]))')

    def close(self):
        for r in self.renderers.values():
            r.close()
        self.mirror.close()


def sim_test(seed=98002, models='runs/vision_v6r', bricks=4, extra_marks=0., offcentre=False, masks_only=False,
             occluder=False):
    """A simulated scene plays the real arm and cameras; the sorter runs on RealEnv: its joints come from the
    'driver', its images from the 'cameras', its jaw masks from the mirror, the fixed cameras' poses and
    intrinsics as a calibration would give them. Scored like src/sorter/run.py."""
    from src.sorter.pipeline import Sorter
    from src.sorter.run import expected_box, final_place, make_env, paint_special_box
    from src.sorter.scenes import LabScene
    from src.vision.train import Inspector
    LabScene.extra_marks, LabScene.offcentre = extra_marks, offcentre
    world = make_env('nominal')
    world.reset(seed=seed, options={'task': 0, 'brick_count': bricks})
    paint_special_box(world)
    intr = {}
    for name in ('top', 'inspect', 'wrist'):
        K, _ = world.camera_calibration(name)
        intr[name] = (K, (world.h, world.w))
    poses = {name: world.camera_calibration(name)[1] for name in ('top', 'inspect')}
    env = RealEnv(SimDriver(world), SimCameras(world), poses, intr, cfg=world.cfg, realtime=False)
    # the mirror's masks against the world's own segmentation, with the arm at home and raised
    agree = []
    for name in ('top', 'inspect', 'wrist'):
        from src.vision.approach import robot_mask
        true = robot_mask(world, world.camera(name, noise=False)[2])
        mine = robot_mask(env.mirror, env.camera(name)[2])
        agree.append((name, int(true.sum()), round(float((true & mine).sum() / max(1, (true | mine).sum())), 3)))
    if masks_only:
        env.close()
        world.close()
        return {'seed': seed, 'mask_iou_arm_pixels': agree}
    insp = Inspector(Path(models), 'CPU')
    s = Sorter(env, insp, log=lambda *m: print(*m, flush=True))

    def holding():  # a brick in the jaws: the jaws stopped short of the empty-grip angle
        if s.current is None or s.empty is None or env.q[5] <= s.empty + .03:
            return None
        site = env.site
        return held_box(env.data.site_xpos[site].copy(), env.data.site_xmat[site].reshape(3, 3).copy(),
                        s.current['size_3d'], s.held)
    if occluder:  # off by default: from the sorter's estimate the box sat a few mm off and did worse (module docstring)
        env.holding = holding
    s.arm.obs = env.observe()
    t0 = time.time()
    entries = s.run([])
    rows = [dict(brick=b.name, kind=b.kind, pose=b.pose, expected=expected_box(world, b), ended=final_place(world, b))
            for b in world.rnd.bricks]
    result = {'seed': seed, 'mask_iou_arm_pixels': agree, 'right': sum(r['expected'] == r['ended'] for r in rows),
              'bricks': rows, 'decisions': [(e['decision'], e['box']) for e in entries],
              'events': [e[0] for e in s.events], 'wall_s': round(time.time() - t0, 1)}
    env.close()
    world.close()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seed', type=int, default=98002)
    p.add_argument('--models', default='runs/vision_v6r')
    p.add_argument('--bricks', type=int, default=4)
    p.add_argument('--masks-only', action='store_true', help='only compare the mirror masks with the true ones')
    a = p.parse_args()
    print(json.dumps(sim_test(a.seed, a.models, a.bricks, masks_only=a.masks_only), indent=1, default=str))


if __name__ == '__main__':
    main()
