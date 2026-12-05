#!/usr/bin/env python3
"""Fit the IK teacher's camera map and grasp geometry to the operators' grasps, without moving the arm.

    uv run --no-project --with av --with numpy --with pyarrow --with pandas --with opencv-python-headless \
        --with mujoco==3.3.7 --with scipy python scripts/ik_teacher_calib.py \
        datasets/NoDepth_1705 datasets/NoDepth_1705.cuts.json --calib <latest_follower_arm.json>

For every recorded grasp the operator got (pick_ok), with the calibration the episodes were recorded with:
- the brick's blob in the top camera's first frame of the episode (before the arm comes near; the prompt's colour,
  the same detector as the teacher's, bricks inside plates skipped);
- the gripper frame where the leader closed (forward kinematics of the follower's measured joints), its jaw axis on
  the table, the lowest jaw-tip height of the piece, and the joints at the piece start and at the close.
Fitted: a homography top pixel -> table point in FK coordinates at the brick-top plane, together with the offset of the
brick centre from the gripper frame (2 values in the jaw frame: the fixed jaw sits ~20 mm off the frame), with a robust
(Huber) loss; a plane through the lowest tip heights (the teacher never goes below it); the operators' tool tilt.
The hand camera's view of the brick at the grasp-piece starts (where each successful grasp began) is the reference
for the hardware check. Writes scripts/ik_teacher_calib.json and the last episode's first top frame (the gate that the
camera has not moved: ik_teacher_collect.py compares it with a live frame).
"""
import argparse
import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ik_teacher_lib as L  # noqa: E402

HERE = Path(__file__).resolve().parent


class Video:
    def __init__(self, root, cam):
        self.root, self.cam, self.open = Path(root), cam, {}

    def frame(self, ep_row, t):
        fi = int(ep_row[f'videos/observation.images.{self.cam}/file_index'])
        ci = int(ep_row[f'videos/observation.images.{self.cam}/chunk_index'])
        t = float(ep_row[f'videos/observation.images.{self.cam}/from_timestamp']) + t
        path = self.root / f'videos/observation.images.{self.cam}/chunk-{ci:03d}/file-{fi:03d}.mp4'
        c = av.open(str(path))
        s = c.streams.video[0]
        c.seek(int(max(0.0, t - 1.0) / s.time_base), stream=s, backward=True)
        for f in c.decode(s):
            if f.pts * s.time_base >= t - 1e-3:
                img = f.to_ndarray(format='bgr24')
                c.close()
                return img
        c.close()
        return None


def arm_region(shape):
    """The parked arm and its cables in the recordings' first frames (right edge, upper half)."""
    m = np.zeros(shape[:2], bool)
    m[:350, 860:] = True
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dataset', type=Path)
    p.add_argument('cuts', type=Path)
    p.add_argument('--filtered-cuts', type=Path, help='path A cuts with the corrected grasp starts (default: '
                   '<dataset>.cuts.pathA_filtered.json if present)')
    p.add_argument('--calib', type=Path, required=True, help='latest_follower_arm.json (the recordings\' calibration)')
    p.add_argument('--xml', type=Path, default=HERE.parent / 'assets/so101/menagerie/so101.xml')
    p.add_argument('--out', type=Path, default=HERE / 'ik_teacher_calib.json')
    p.add_argument('--ref-frame', type=Path, default=HERE.parent / 'datasets/ik_teacher/ref_top.jpg')
    p.add_argument('--sheet', type=Path, default=HERE.parent / 'datasets/ik_teacher/calib_sheet.jpg')
    a = p.parse_args()

    kin = L.Kin(a.xml, a.calib)
    cuts = json.loads(a.cuts.read_text())['episodes']
    fcuts_path = a.filtered_cuts or a.cuts.with_name(a.cuts.name.replace('.cuts.json', '.cuts.pathA_filtered.json'))
    fcuts = json.loads(fcuts_path.read_text())['episodes'] if fcuts_path.exists() else {}
    fps = 30.0
    eps = pd.read_parquet(a.dataset / 'meta/episodes')
    data = pd.concat(pd.read_parquet(f) for f in sorted((a.dataset / 'data').rglob('*.parquet')))
    top, hand = Video(a.dataset, 'top'), Video(a.dataset, 'hand')

    # the reference view: the last episode's first top frame; every episode's pixels are taken into it (the camera
    # moved 2-3 px during the session)
    last_ep = int(eps.episode_index.max())
    ref_img = top.frame(eps[eps.episode_index == last_ep].iloc[0], 0.0)
    rows = []
    for k in sorted(cuts, key=int):
        c = cuts[k]
        mk = c.get('marks') or {}
        if c.get('discard') or not c.get('pick_ok') or 'above_brick' not in mk or 'lifted' not in mk:
            continue
        e = int(k)
        g = data[data.episode_index == e].sort_values('frame_index')
        st, ac = np.stack(g['observation.state'].to_numpy()), np.stack(g['action'].to_numpy())
        a0, a1 = int(mk['above_brick'] * fps), int(mk['lifted'] * fps)
        fa0 = int(((fcuts.get(k) or {}).get('marks') or {}).get('above_brick', mk['above_brick']) * fps)
        closing = np.where(ac[a0:a1 + 1, 5] < 10)[0]
        if not len(closing):
            continue
        ci = a0 + int(closing[0])
        ticks = kin.m100_to_ticks(st[ci])
        site, R = kin.fk(ticks)
        z_tips = [kin.fk(kin.m100_to_ticks(s))[0][2] for s in st[a0:a1 + 1]]
        start_xyz, _ = kin.fk(kin.m100_to_ticks(st[fa0]))
        jaw = R[:2, 2] / np.linalg.norm(R[:2, 2])
        tilt = float(np.degrees(np.arccos(np.clip(-R[2, 0], -1, 1))))
        lab = c['label']
        name = f"{lab['colour']} {lab['shape'].split()[0]}"
        ep_row = eps[eps.episode_index == e].iloc[0]
        img = top.frame(ep_row, 0.0)
        blobs = L.find_blobs(img, colours=(lab['colour'],), exclude=arm_region(img.shape))
        He, moved, n_in = L.view_shift(ref_img, img)
        if He is None:
            print(f'ep {e}: no view match with the reference, skipped', flush=True)
            continue
        for b in blobs:
            b['centre'] = tuple(cv2.perspectiveTransform(np.array(b['centre'], np.float64).reshape(1, 1, 2), He).reshape(2))
        himg = hand.frame(ep_row, fa0 / fps)
        hb = L.find_blobs(himg, colours=(lab['colour'],), min_area=800, max_area=200000, plates=False) if himg is not None else []
        hb = min(hb, key=lambda b: np.hypot(b['centre'][0] - 320, b['centre'][1] - 300)) if hb else None
        rows.append(dict(ep=e, name=name, site=site, jaw=jaw, tilt=tilt, zmin=float(min(z_tips)), z_start=float(start_xyz[2]),
                         start_xy=start_xyz[:2], q_close=kin.ticks_to_rad(ticks)[:5], q_start=kin.ticks_to_rad(kin.m100_to_ticks(st[fa0]))[:5],
                         grip_start=float(st[fa0][5]), grip_act_start=float(ac[fa0][5]), grip_close=float(st[min(ci + 15, a1)][5]),
                         blobs=blobs, img=img, moved=moved, hand=None if hb is None else (hb['centre'], hb['area'])))
        print(f'ep {e:3d} {name:10s} view moved {moved:4.1f} px, blobs {len(blobs)} site {np.round(site * 100, 1)} cm tilt {tilt:4.1f} zmin {min(z_tips) * 100:5.1f}',
              flush=True)

    # 1st pass: one candidate per episode (green: the larger blob for 2x4, else the smaller), RANSAC homography
    def pick(r, pred=None):
        bs = r['blobs']
        if not bs:
            return None
        if pred is not None:
            return min(bs, key=lambda b: np.hypot(*(np.array(b['centre']) - pred)))
        if r['name'] == 'green 2x4':
            return max(bs, key=lambda b: b['area'])
        if r['name'] == 'green 2x2':
            return min(bs, key=lambda b: b['area'])
        return bs[0]

    def target_xy(r, off):
        j = r['jaw']
        return r['site'][:2] + off[0] * j + off[1] * np.array([-j[1], j[0]])

    off0 = np.array([-0.004, 0.0])
    sel = [(r, pick(r)) for r in rows]
    sel = [(r, b) for r, b in sel if b is not None]
    src = np.array([b['centre'] for _, b in sel])
    dst = np.array([target_xy(r, off0) for r, _ in sel])
    H0, inl = cv2.findHomography(src, dst, cv2.RANSAC, 0.012)
    print(f'first pass: {int(inl.sum())} of {len(sel)} inliers', flush=True)

    # 2nd pass: the blob nearest the predicted pixel, then a joint robust fit of H and the jaw offset
    Hinv = np.linalg.inv(H0)
    sel = []
    for r in rows:
        pred = cv2.perspectiveTransform(target_xy(r, off0).reshape(1, 1, 2), Hinv).reshape(2)
        b = pick(r, pred)
        if b is not None and np.hypot(*(np.array(b['centre']) - pred)) < 60:
            sel.append((r, b))
    src = np.array([b['centre'] for _, b in sel], float)

    def resid(x):
        H = np.append(x[:8], 1.0).reshape(3, 3)
        pr = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
        return (pr - np.array([target_xy(r, x[8:10]) for r, _ in sel])).ravel()

    x0 = np.append((H0 / H0[2, 2]).ravel()[:8], off0)
    fit = least_squares(resid, x0, loss='huber', f_scale=0.004, x_scale='jac')
    H = np.append(fit.x[:8], 1.0).reshape(3, 3)
    off = fit.x[8:10]
    err = np.linalg.norm(resid(fit.x).reshape(-1, 2), axis=1)
    keep = err < 0.015
    print(f'fit on {len(sel)} grasps: jaw offset {np.round(off * 1000, 1)} mm (along the jaw axis, across); residuals '
          f'median {np.median(err) * 1000:.1f} mm, rms {np.sqrt(np.mean(err ** 2)) * 1000:.1f}, p90 {np.percentile(err, 90) * 1000:.1f}, '
          f'max {err.max() * 1000:.1f}; under 15 mm: {int(keep.sum())}', flush=True)
    # refit on the inliers only (a moved brick, a wrong blob)
    sel = [s for s, k in zip(sel, keep) if k]
    src = np.array([b['centre'] for _, b in sel], float)
    fit = least_squares(resid, fit.x, loss='huber', f_scale=0.004, x_scale='jac')
    H, off = np.append(fit.x[:8], 1.0).reshape(3, 3), fit.x[8:10]
    err = np.linalg.norm(resid(fit.x).reshape(-1, 2), axis=1)
    # the uncertainty of the map's mean: half-sample bootstrap of the fit
    rng = np.random.default_rng(0)
    boots = []
    full_sel, full_src = sel, src
    for _ in range(30):
        idx = rng.choice(len(full_sel), len(full_sel), replace=True)
        sel, src = [full_sel[i] for i in idx], full_src[idx]
        bx = least_squares(resid, fit.x, loss='huber', f_scale=0.004, x_scale='jac').x
        Hb = np.append(bx[:8], 1.0).reshape(3, 3)
        boots.append(cv2.perspectiveTransform(full_src.reshape(-1, 1, 2), Hb).reshape(-1, 2))
    sel, src = full_sel, full_src
    sd = np.linalg.norm(np.std(np.array(boots), axis=0), axis=1) * 1000  # per grasp point, mm
    spread = float(np.median(sd))
    print(f'bootstrap sd of the map at the grasp points: median {np.median(sd):.1f} mm, max {sd.max():.1f} mm', flush=True)
    print(f'refit on {len(sel)}: jaw offset {np.round(off * 1000, 1)} mm; residuals median {np.median(err) * 1000:.1f} mm, '
          f'rms {np.sqrt(np.mean(err ** 2)) * 1000:.1f}, max {err.max() * 1000:.1f}; bootstrap spread of the map '
          f'{spread:.1f} mm (median)', flush=True)

    used = [r for r, _ in sel]
    pts = np.array([target_xy(r, off) for r in used])
    zmin = np.array([r['zmin'] for r in used])
    # plane z = c0 + cx x + cy y through the lowest tip heights, robust
    A = np.c_[np.ones(len(pts)), pts]
    pl = least_squares(lambda c: A @ c - zmin, np.array([0.003, 0, 0]), loss='huber', f_scale=0.003).x
    pres = A @ pl - zmin
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
    tilts = np.array([r['tilt'] for r in used])
    hand = {}
    for r in used:
        if r['hand']:
            hand.setdefault(r['name'], []).append([*r['hand'][0], r['hand'][1]])
    hand_ref = {n: np.median(np.array(v), axis=0).round(1).tolist() for n, v in hand.items()}
    allh = np.array([x for v in hand.values() for x in v])
    out = {
        'about': 'ik_teacher_calib.py: top pixel (1280x720) -> FK xy (m) at the brick-top plane, fitted to the operators\' '
                 'grasps (NoDepth_1705, calibration latest_follower_arm.json, kinematics tick 2047 = 0 rad, site gripperframe)',
        'dataset': str(a.dataset.name), 'calibration': str(a.calib.name), 'n_grasps': len(used),
        'H_px_to_xy': H.tolist(), 'jaw_offset_m': off.round(5).tolist(),
        'residual_mm': {'median': round(float(np.median(err)) * 1000, 1), 'rms': round(float(np.sqrt(np.mean(err ** 2))) * 1000, 1),
                        'max': round(float(err.max()) * 1000, 1), 'map_bootstrap_sd': round(float(spread), 1)},
        'low_plane': {'coef': pl.round(5).tolist(), 'about': 'lowest jaw-tip height of the operators\' grasps: z = c0 + cx x + cy y (m)',
                      'resid_mm_p10_p50_p90': (np.percentile(pres, [10, 50, 90]) * 1000).round(1).tolist()},
        'tilt_deg': {'median': round(float(np.median(tilts)), 1), 'p10': round(float(np.percentile(tilts, 10)), 1),
                     'p90': round(float(np.percentile(tilts, 90)), 1), 'about': 'tool axis from straight down at the close'},
        'start_height_cm': (np.percentile([r['z_start'] for r in used], [10, 25, 50, 75, 90]) * 100).round(1).tolist(),
        'grip_start_m100': {'state': round(float(np.median([r['grip_start'] for r in used])), 1),
                            'action': round(float(np.median([r['grip_act_start'] for r in used])), 1)},
        'grip_closed_on_brick_m100': {n: round(float(np.median([r['grip_close'] for r in used if r['name'] == n])), 1)
                                      for n in sorted({r['name'] for r in used})},
        'hull_xy': hull.round(4).tolist(),
        'hand_ref': {'per_brick': hand_ref, 'all': np.median(allh, axis=0).round(1).tolist() if len(allh) else None,
                     'about': 'hand camera 640x480 at the grasp-piece starts: brick blob centre u, v and area (px), median'},
        'seeds': [{'ep': r['ep'], 'name': r['name'], 'xy': target_xy(r, off).round(4).tolist(), 'q_close': np.round(r['q_close'], 4).tolist(),
                   'q_start': np.round(r['q_start'], 4).tolist(), 'z_start': round(r['z_start'], 4), 'jaw_yaw': round(float(np.arctan2(r['jaw'][1], r['jaw'][0])), 4)}
                  for r in used],
    }
    a.out.write_text(json.dumps(out, indent=1))
    print(f'lowest-point plane {np.round(pl * [100, 1, 1], 3)} (cm at the origin, slopes), residuals p10/50/90 '
          f'{np.round(np.percentile(pres, [10, 50, 90]) * 1000, 1)} mm; tool tilt median {np.median(tilts):.1f} deg '
          f'(p10 {np.percentile(tilts, 10):.1f}, p90 {np.percentile(tilts, 90):.1f}); hand reference {out["hand_ref"]["all"]}\n'
          f'-> {a.out}', flush=True)

    # the gate frame: the last episode's first top frame; and a contact sheet to look at
    a.ref_frame.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.ref_frame), ref_img)
    print(f"view shift of the episodes against the reference: median {np.median([r['moved'] for r in rows]):.1f} px, "
          f"max {max(r['moved'] for r in rows):.1f} px", flush=True)
    tiles = []
    for (r, b), e_ in list(zip(sel, err))[:24]:
        im = r['img'].copy()
        pr = cv2.perspectiveTransform(target_xy(r, off).reshape(1, 1, 2), np.linalg.inv(H)).reshape(2)
        cv2.drawContours(im, [b['contour']], -1, (255, 0, 255), 2)  # own pixels; centre and cross in the reference's
        cv2.drawMarker(im, (int(pr[0]), int(pr[1])), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
        u, v = int(b['centre'][0]), int(b['centre'][1])
        crop = im[max(0, v - 90):v + 90, max(0, u - 120):u + 120]
        crop = cv2.resize(crop, (240, 180))
        cv2.putText(crop, f"{r['ep']} {r['name']} {e_ * 1000:.0f}mm", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
        cv2.putText(crop, f"{r['ep']} {r['name']} {e_ * 1000:.0f}mm", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(crop)
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
    cv2.imwrite(str(a.sheet), sheet)
    print(f'contact sheet (magenta: detected brick, yellow: where the fit puts the grasp) -> {a.sheet}')


if __name__ == '__main__':
    main()
