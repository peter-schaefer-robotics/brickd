"""Where the fixed cameras stand relative to the robot base, from a printed ChArUco board, and the sorter using it.

The sorter turns overhead pixels and depth into robot coordinates, so on the real setup it needs each fixed camera's pose in
the robot base frame. A ChArUco board (a chessboard with a small ArUco code in every white square) lying flat at a
known place on the table gives it from one image per camera: OpenCV finds the corners, solvePnP gives the board in
the camera frame, and the board's known pose in the robot frame chains that into base_from_optical
(src/perception/calibrate_camera.py). The result goes to configs/site_cameras.yaml, which the sorter reads.

    python -m src.sorter.calibrate board                    # A4 PDF to print at 100 % (check: a square is 35 mm)
    python -m src.sorter.calibrate sim-test                 # in the simulation: shifted camera, recovered pose, grasps
    python -m src.sorter.calibrate sim-intrinsics           # in the simulation: focal length from rendered pictures
    python -m src.sorter.calibrate drift --image top.png --camera top --board-x 0.26 --board-y 0 --board-yaw 90
                                                            # has a camera moved since its calibration?
    python -m src.sorter.calibrate intrinsics --image 'cal/station_*.png' --camera inspect   # cameras without known
                                                            # intrinsics (the webcam): 10+ pictures of the board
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


def board_sheet(path, dpi=300):
    """The board on an A4 landscape page at true size (PDF or image), with the origin corner and its axes marked and a
    100 mm check bar; everything stays 6 mm inside the page edge, where printers print. Print at 100 % ("actual
    size"), then measure the bar and one square."""
    from PIL import Image, ImageDraw, ImageFont
    mm = dpi / 25.4
    page = Image.new('L', (round(297 * mm), round(210 * mm)), 255)
    img = board_image(px_per_m=dpi / 0.0254, margin_m=0)
    x0, y0 = round(20 * mm), round(22 * mm)            # the board's origin corner on the page
    page.paste(Image.fromarray(img), (x0, y0))
    d = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=round(3 * mm))
    at = lambda x, y: (x0 + round(x * mm), y0 + round(y * mm))   # page point, mm from the origin corner
    d.text(at(0, -16), f'ChArUco {SQUARES[0]}x{SQUARES[1]}, DICT_4X4_50, squares {SQUARE_M * 1000:.0f} mm, markers '
           f'{MARKER_M * 1000:.0f} mm. Print at 100 % (actual size), glue onto flat card, lay it flat on the table.',
           fill=0, font=font)
    d.text(at(0, -11), 'On the real setup: measure where the origin corner lies in the robot base frame and the angle of the x '
           'arrow to the base x axis (--board-x, --board-y, --board-yaw).', fill=0, font=font)
    r = round(1.5 * mm)
    d.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], outline=0, width=round(.4 * mm))
    d.text(at(-13, -5), 'origin', fill=0, font=font)
    d.line([at(4, -4), at(34, -4)], fill=0, width=round(.5 * mm))                    # x: along the 7 squares
    d.polygon([at(34, -5.3), at(37, -4), at(34, -2.7)], fill=0)
    d.text(at(39, -5.6), 'x', fill=0, font=font)
    d.line([at(-4, 4), at(-4, 34)], fill=0, width=round(.5 * mm))                    # y: along the 5 squares
    d.polygon([at(-5.3, 34), at(-4, 37), at(-2.7, 34)], fill=0)
    d.text(at(-5, 38), 'y', fill=0, font=font)
    by = SQUARES[1] * SQUARE_M * 1000 + 6
    d.line([at(0, by), at(100, by)], fill=0, width=round(.5 * mm))
    for t in (0, 50, 100):
        d.line([at(t, by - 1.5), at(t, by + 1.5)], fill=0, width=round(.4 * mm))
    d.text(at(104, by - 1.6), f'100 mm check bar; one square must measure {SQUARE_M * 1000:.0f} mm', fill=0, font=font)
    page.save(path, resolution=dpi)
    return path


def base_from_board(x, y, yaw_deg, z=0.0):
    """The board frame (OpenCV's: x along the rows of squares, y along the columns, z into the table) in the robot
    base frame, for a board lying flat with its origin corner at (x, y) and its x axis turned yaw from the base x."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    T = np.eye(4)
    T[:3, :3] = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1]])  # x along yaw, y to its right, z down into the table
    T[:3, 3] = [x, y, z]
    return T


def intrinsics(images):
    """Camera matrix and distortion from several pictures of the board (different angles and distances; 10 or more
    on the real setup): (K, dist, reprojection error in px, pictures used, image size)."""
    detector = cv2.aruco.CharucoDetector(board())
    obj, pts, size = [], [], None
    for img in images:
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        corners, ids, _, _ = detector.detectBoard(gray)
        if ids is None or len(ids) < 8:
            continue
        o, i = board().matchImagePoints(corners, ids)
        obj.append(o)
        pts.append(i)
    if len(obj) < 3:
        raise ValueError(f'the board was found in {len(obj)} pictures; at least 3 are needed (10 or more on the real setup)')
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, pts, size, None, None)
    return K, dist.ravel(), float(rms), len(obj), size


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
    for name, entry in cameras.items():  # merged per camera: intrinsics written earlier stay
        data.setdefault('cameras', {}).setdefault(name, {}).update(entry)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def site_poses(path=SITE_FILE):
    """name -> base_from_optical from the site file, or {} without one."""
    if not Path(path).exists():
        return {}
    cams = (yaml.safe_load(Path(path).read_text()) or {}).get('cameras', {})
    return {name: from_config(c) for name, c in cams.items()}


def drift(image, camera, K, dist, board_pose, path=SITE_FILE):
    """How far a fixed camera has moved since its calibration: its pose from the board in this image against the
    one in the site file, as (mm, degrees, the new base_from_optical). The interface for continuous tracking (the
    backlog item): call it whenever the board, or a marker sheet fixed at a known place, is in view (at every
    survey, say), log the result, and recalibrate, or take the new pose, once it exceeds MAX_ERROR."""
    T_now, _ = calibrate(image, K, dist, base_from_board(*board_pose), board())
    known = site_poses(path)
    if camera not in known:
        raise KeyError(f'{camera} is not calibrated in {path}')
    err_m, err_deg = pose_error(T_now, known[camera])
    return err_m * 1000, err_deg, T_now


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


def look_at(pos, target, roll_deg=0.0):
    """MuJoCo camera axes (xyaxes: right, up) of a camera at pos looking at target, turned roll about its view."""
    f = np.asarray(target, float) - pos
    f /= np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    r = np.radians(roll_deg)
    right, up = np.cos(r) * right + np.sin(r) * up, -np.sin(r) * right + np.cos(r) * up
    return list(np.r_[right, up])


def sim_intrinsics(board_pose=(0.08, 0.09, 0.0), views=12, seed=0):
    """The intrinsics calibration as on the real setup (the board seen close up from many angles), on rendered pictures:
    the top camera is put on a half sphere around the board, 0.28-0.42 m away, tilted 10-40 degrees and rolled, and
    the result is compared with the simulated camera's true focal length and centre."""
    import mujoco as mj
    from src.common import config
    import src.sorter.scenes as scenes
    from src.sorter.pipeline import SURVEY_POSE
    c, sn = np.cos(np.radians(board_pose[2])), np.sin(np.radians(board_pose[2]))
    centre = np.array([board_pose[0], board_pose[1], 0.001]) + SQUARE_M * np.array(
        [SQUARES[0] / 2 * c + SQUARES[1] / 2 * sn, SQUARES[0] / 2 * sn - SQUARES[1] / 2 * c, 0])
    rng = np.random.default_rng(seed)
    shots, K_true = [], None
    for _ in range(views):
        el, az, d = np.radians(rng.uniform(10, 40)), rng.uniform(0, 2 * np.pi), rng.uniform(0.28, 0.42)
        pos = centre + d * np.array([np.sin(el) * np.cos(az), np.sin(el) * np.sin(az), np.cos(el)])
        cfg = copy.deepcopy(config())
        cfg['cameras']['top'] = {'pos': pos.tolist(), 'xyaxes': look_at(pos, centre, rng.uniform(-30, 30)),
                                 'fovy': cfg['cameras']['top'].get('fovy', 43.4)}
        scenes.LabScene.charuco = board_pose
        env = scenes.SceneEnv(cfg=cfg, dr_profile='nominal', wrist_color_mode='rgb', cameras=('wrist',))
        env.reset(seed=0, options={'task': 0, 'brick_count': 1})
        scenes.LabScene.charuco = None
        env.data.qpos[env.qidx[:5]] = SURVEY_POSE
        mj.mj_forward(env.model, env.data)
        rgb, _, _, K_true, _ = env.camera('top', noise=False)
        shots.append(rgb[..., ::-1].copy())
        env.close()
    K, dist, rms, n, _ = intrinsics(shots)
    errs = [abs(K[0, 0] / K_true[0, 0] - 1), abs(K[1, 1] / K_true[1, 1] - 1)]
    off = float(np.hypot(K[0, 2] - K_true[0, 2], K[1, 2] - K_true[1, 2]))
    print(f'intrinsics from {n} of {len(shots)} pictures: fx {K[0, 0]:.1f} (true {K_true[0, 0]:.1f}), fy {K[1, 1]:.1f} '
          f'(true {K_true[1, 1]:.1f}), centre ({K[0, 2]:.1f}, {K[1, 2]:.1f}) (true ({K_true[0, 2]:.1f}, {K_true[1, 2]:.1f})); '
          f'reprojection {rms:.2f} px; focal length within {max(errs) * 100:.1f} %, centre within {off:.1f} px; '
          f'pass: {max(errs) <= 0.02 and off <= 10}')
    return K, K_true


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
    knock = (shift[0] + .003, shift[1], shift[2], shift[3] + .5)   # the mount knocked: 3 mm and 0.5 degrees more
    env, _ = sim_scene(knock, board_pose)
    env.data.qpos[env.qidx[:5]] = SURVEY_POSE
    mj.mj_forward(env.model, env.data)
    rgb2, _, _, K2, T_knock = env.camera('top', noise=False)
    env.close()
    moved_mm, moved_deg, _ = drift(rgb2[..., ::-1].copy(), 'top', K2, np.zeros(5), (*board_pose[:2], board_pose[2], .0011), site)
    true_mm, true_deg = pose_error(T_knock, T_true)
    print(f'drift check after a knock of {true_mm * 1000:.1f} mm and {true_deg:.2f} deg: measured {moved_mm:.1f} mm '
          f'and {moved_deg:.2f} deg against the calibration')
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
    p.add_argument('what', choices=['board', 'sim-test', 'sim-intrinsics', 'intrinsics', 'image', 'drift'])
    p.add_argument('--out', help='board: PNG path; image: site file (default configs/site_cameras.yaml)')
    p.add_argument('--image', help='image: the picture of the board; intrinsics: a glob of 10 or more pictures')
    p.add_argument('--camera', default='top')
    for k in ('fx', 'fy', 'cx', 'cy', 'fovy'):
        p.add_argument(f'--{k}', type=float)
    p.add_argument('--board-x', type=float), p.add_argument('--board-y', type=float), p.add_argument('--board-yaw', type=float, default=0.)
    a = p.parse_args()
    if a.what == 'board':
        out = Path(a.out or 'assets/calib/charuco_7x5_35mm_A4.pdf')
        out.parent.mkdir(parents=True, exist_ok=True)
        board_sheet(out)
        print(f'{out}: print at 100 % ("actual size"); the check bar must measure 100 mm, a square {SQUARE_M * 1000:.0f} mm')
    elif a.what == 'sim-test':
        sim_test()
    elif a.what == 'sim-intrinsics':
        sim_intrinsics()
    elif a.what == 'intrinsics':
        import glob
        files = sorted(glob.glob(a.image))
        K, dist, rms, n, size = intrinsics([cv2.imread(f) for f in files])
        entry = {'fx': round(float(K[0, 0]), 2), 'fy': round(float(K[1, 1]), 2), 'cx': round(float(K[0, 2]), 2),
                 'cy': round(float(K[1, 2]), 2), 'dist': [round(float(v), 5) for v in dist], 'size': list(size),
                 'intrinsics_rms_px': round(rms, 3), 'intrinsics_pictures': n}
        site = Path(a.out) if a.out else SITE_FILE
        data = (yaml.safe_load(site.read_text()) or {}) if site.exists() else {}
        data.setdefault('cameras', {}).setdefault(a.camera, {}).update(entry)
        site.write_text(yaml.safe_dump(data, sort_keys=False))
        print(f'{a.camera}: {entry} from {n} of {len(files)} pictures -> {site}')
    else:  # image (calibrate and write) or drift (only compare with the calibration)
        img = cv2.imread(a.image)
        site = Path(a.out) if a.out else SITE_FILE
        known = ((yaml.safe_load(site.read_text()) or {}).get('cameras', {}).get(a.camera, {}) if site.exists() else {})
        if a.fx is None and 'fx' not in known:
            raise SystemExit(f'no intrinsics for {a.camera}: give --fx --fy --cx --cy, or run intrinsics first')
        fx, fy, cx, cy = (getattr(a, k) if getattr(a, k) is not None else known[k] for k in ('fx', 'fy', 'cx', 'cy'))
        dist = np.zeros(5) if a.fx is not None else np.asarray(known.get('dist', np.zeros(5)), float)
        a.fy = fy
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        if a.what == 'drift':
            mm, deg, _ = drift(img, a.camera, K, dist, (a.board_x, a.board_y, a.board_yaw), site)
            ok = mm <= MAX_ERROR[0] * 1000 and deg <= MAX_ERROR[1]
            print(f'{a.camera} moved {mm:.1f} mm and {deg:.2f} deg since its calibration: ' + ('fine' if ok else 'recalibrate'))
            return
        T, rms = calibrate(img, K, dist, base_from_board(a.board_x, a.board_y, a.board_yaw), board())
        fovy = a.fovy or float(np.degrees(2 * np.arctan(img.shape[0] / 2 / a.fy)))
        path = write_site({a.camera: {**to_config(T, fovy), 'rms_px': round(rms, 3)}}, Path(a.out) if a.out else SITE_FILE)
        print(f'{a.camera}: {to_config(T, fovy)} (reprojection {rms:.2f} px) -> {path}')


if __name__ == '__main__':
    main()
