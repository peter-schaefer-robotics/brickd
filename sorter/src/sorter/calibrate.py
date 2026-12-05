"""Where the fixed cameras stand relative to the robot base, from a printed ChArUco board, and the sorter using it.

The sorter turns overhead pixels and depth into robot coordinates, so on the real setup it needs each fixed camera's pose in
the robot base frame. A ChArUco board (a chessboard with a small ArUco code in every white square) lying flat at a
known place on the table gives it from one image per camera: OpenCV finds the corners, solvePnP gives the board in
the camera frame, and the board's known pose in the robot frame chains that into base_from_optical
(src/perception/calibrate_camera.py). The result goes to configs/site_cameras.yaml, which the sorter reads.

    python -m src.sorter.calibrate board                    # the A4 board to print at 100 % (check: a square is 35 mm)
    python -m src.sorter.calibrate sim-test                 # in the simulation: shifted camera, recovered pose, grasps
    python -m src.sorter.calibrate image --image top.png --camera top --fx 604.7 --fy 603.8 --cx 304.2 --cy 239.0 \\
        --board-x 0.26 --board-y 0 --board-yaw 90          # on the real setup, one picture per fixed camera

On the real setup: put the board flat where the table is empty, measure where its corner lies and how it is turned relative to
the robot base (or let the gripper touch two of its corners and read the arm's position), photograph it with each
fixed camera at the recording resolution, and run `image` once per camera. Recalibrate whenever a camera mount moves.
"""
import argparse
import copy
import os
import sys
import tempfile
from pathlib import Path

if sys.platform == 'darwin':
    os.environ.setdefault('MUJOCO_GL', 'cgl')

import cv2
import numpy as np
import yaml

from src.perception.calibrate_camera import calibrate

SQUARES, SQUARE_M, MARKER_M = (7, 5), 0.035, 0.026   # fits A4 landscape: 245 x 175 mm
SITE_FILE = Path(__file__).resolve().parents[2] / 'configs' / 'site_cameras.yaml'
MAX_ERROR = (0.005, 1.0)   # pass: within 5 mm and 1 degree of the true pose (simulation test)


def board():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.CharucoBoard(SQUARES, SQUARE_M, MARKER_M, dictionary)


def board_image(px_per_m=8000, margin_m=0.005):
    """The board as an image, px_per_m pixels per metre, with a white margin."""
    size = (int(SQUARES[0] * SQUARE_M * px_per_m), int(SQUARES[1] * SQUARE_M * px_per_m))
    img = board().generateImage(size, marginSize=0)
    pad = int(margin_m * px_per_m)
    return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


def base_from_board(x, y, yaw_deg, z=0.0):
    """The board frame (OpenCV's: x along the rows of squares, y along the columns, z into the table) in the robot
    base frame, for a board lying flat with its origin corner at (x, y) and its x axis turned yaw from the base x."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    T = np.eye(4)
    T[:3, :3] = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1]])  # x along yaw, y to its right, z down into the table
    T[:3, 3] = [x, y, z]
    return T


def from_config(cam):
    """base_from_optical of a camera given as in configs/sim_env.yaml (pos and xyaxes)."""
    x = np.asarray(cam['xyaxes'][:3], float)
    y = np.asarray(cam['xyaxes'][3:], float)
    x /= np.linalg.norm(x)
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    R = np.c_[x, y, np.cross(x, y)]
    T = np.eye(4)
    T[:3, :3] = R @ np.diag([1, -1, -1])  # MuJoCo camera frame (looks along -z, y up) -> optical (z forward, y down)
    T[:3, 3] = cam['pos']
    return T


def to_config(T, fovy):
    """A base_from_optical pose as a camera entry of the lab config (pos, xyaxes, fovy)."""
    R = T[:3, :3] @ np.diag([1, -1, -1])
    return {'pos': [round(float(v), 5) for v in T[:3, 3]],
            'xyaxes': [round(float(v), 5) for v in np.r_[R[:, 0], R[:, 1]]], 'fovy': round(float(fovy), 2)}


def pose_error(A, B):
    """(translation error in m, rotation error in degrees) between two 4x4 poses."""
    dR = A[:3, :3].T @ B[:3, :3]
    return float(np.linalg.norm(A[:3, 3] - B[:3, 3])), float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))


def write_site(cameras, path=SITE_FILE):
    """cameras: name -> {'pos', 'xyaxes', 'fovy', 'rms_px'}. Kept next to what is already there."""
    data = yaml.safe_load(path.read_text()) if path.exists() else {}
    data = data or {}
    data.setdefault('cameras', {}).update(cameras)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def site_poses(path=SITE_FILE):
    """name -> base_from_optical from the site file, or {} without one."""
    if not Path(path).exists():
        return {}
    cams = (yaml.safe_load(Path(path).read_text()) or {}).get('cameras', {})
    return {name: from_config(c) for name, c in cams.items()}


# ------------------------------------------------------------------ simulation test
def sim_scene(shift, board_pose, seed=0, kind='brick_2x4'):
    """The sorter's scene with the board on the table and the overhead camera moved by shift = (dx, dy, dz, tilt)."""
    from src.common import config
    import src.sorter.scenes as scenes
    cfg = copy.deepcopy(config())
    cfg['brick']['kinds'] = {kind: 1.0}
    top = cfg['cameras']['top']
    nominal = copy.deepcopy(top)
    top['pos'] = list(np.asarray(top['pos']) + shift[:3])
    axes = np.asarray(top['xyaxes'], float).reshape(2, 3)
    tilt = cv2.Rodrigues(np.radians(shift[3]) * np.array([1., 0., 0.]))[0]
    top['xyaxes'] = list((axes @ tilt.T).ravel())
    scenes.LabScene.charuco = board_pose
    env = scenes.SceneEnv(cfg=cfg, dr_profile='nominal', wrist_color_mode='rgb', cameras=('wrist',))
    env.reset(seed=seed, options={'task': 0, 'brick_count': 1})
    scenes.LabScene.charuco = None
    return env, nominal


def sim_test(shift=(0.015, -0.010, 0.010, 1.0), board_pose=(0.08, 0.09, 0.0), seeds=(96000, 96001, 96002)):
    """1. The camera pose recovered from the board against the truth. 2. Single-brick sorting with the sorter
    believing the nominal (unshifted) pose, and believing the calibrated one."""
    from pathlib import Path as P
    from src.sorter.pipeline import Sorter
    from src.sorter.run import final_place, paint_special_box
    from src.vision.train import Inspector
    import mujoco as mj
    from src.sorter.pipeline import SURVEY_POSE
    env, nominal = sim_scene(shift, board_pose)
    env.data.qpos[env.qidx[:5]] = SURVEY_POSE  # the arm raised out of the camera's view, as on the real setup
    mj.mj_forward(env.model, env.data)
    rgb, _, _, K, T_true = env.camera('top', noise=False)
    base_board = base_from_board(*board_pose, z=.0011)  # the simulated board's top surface (on the real setup: its thickness)
    T_est, rms = calibrate(rgb[..., ::-1].copy(), K, np.zeros(5), base_board, board())
    err_m, err_deg = pose_error(T_est, T_true)
    fovy = float(env.model.cam_fovy[env.model.camera('top').id])
    env.close()
    print(f'recovered the moved camera within {err_m * 1000:.1f} mm and {err_deg:.2f} deg (reprojection {rms:.2f} px); '
          f'pass: {err_m <= MAX_ERROR[0] and err_deg <= MAX_ERROR[1]}')
    site = Path(tempfile.gettempdir()) / 'site_cameras_simtest.yaml'
    site.unlink(missing_ok=True)
    write_site({'top': {**to_config(T_est, fovy), 'rms_px': round(rms, 3)}}, site)
    insp = Inspector(P('runs/vision_v5b'), 'CPU')
    rows = {}
    for belief, poses in (('nominal', {'top': from_config(nominal)}), ('calibrated', site_poses(site))):
        ok, errs = 0, []
        for seed in seeds:
            env, _ = sim_scene(shift, None, seed=seed)
            paint_special_box(env)
            b = env.rnd.bricks[0]
            s = Sorter(env, insp, log=lambda *_: None, station=False)
            s.camera_poses = poses
            s.arm.obs = env.observe()
            s.calibrate_gripper()
            nodes = s.survey()
            if nodes:
                errs.append(float(np.linalg.norm(nodes[0]['pos_3d'][:2] - env.brick_position(b.name)[:2])))
                s.sort_one(nodes[0], 'good', [])
                ok += final_place(env, b) == 'bin_good'
            env.close()
        rows[belief] = (ok, len(seeds), np.mean(errs) if errs else float('nan'))
        print(f'sorter believing the {belief} camera pose: {ok}/{len(seeds)} into the box, '
              f'brick position off by {rows[belief][2] * 1000:.1f} mm on average')
    return err_m, err_deg, rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=['board', 'sim-test', 'image'])
    p.add_argument('--out', help='board: PNG path; image: site file (default configs/site_cameras.yaml)')
    p.add_argument('--image'), p.add_argument('--camera', default='top')
    for k in ('fx', 'fy', 'cx', 'cy', 'fovy'):
        p.add_argument(f'--{k}', type=float)
    p.add_argument('--board-x', type=float), p.add_argument('--board-y', type=float), p.add_argument('--board-yaw', type=float, default=0.)
    a = p.parse_args()
    if a.what == 'board':
        out = Path(a.out or 'assets/calib/charuco_7x5_35mm_A4.png')
        out.parent.mkdir(parents=True, exist_ok=True)
        img = board_image(px_per_m=300 / 0.0254)  # 300 dpi
        cv2.imwrite(str(out), img)
        print(f'{out}: print at 100 % (300 dpi); a square must measure {SQUARE_M * 1000:.0f} mm')
    elif a.what == 'sim-test':
        sim_test()
    else:
        img = cv2.imread(a.image)
        K = np.array([[a.fx, 0, a.cx], [0, a.fy, a.cy], [0, 0, 1]])
        T, rms = calibrate(img, K, np.zeros(5), base_from_board(a.board_x, a.board_y, a.board_yaw), board())
        fovy = a.fovy or float(np.degrees(2 * np.arctan(img.shape[0] / 2 / a.fy)))
        path = write_site({a.camera: {**to_config(T, fovy), 'rms_px': round(rms, 3)}}, Path(a.out) if a.out else SITE_FILE)
        print(f'{a.camera}: {to_config(T, fovy)} (reprojection {rms:.2f} px) -> {path}')


if __name__ == '__main__':
    main()
