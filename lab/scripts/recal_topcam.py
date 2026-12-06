"""Re-base the overhead camera after it was knocked (run ON the Intel robot laptop, chain stopped, arm parked).

The sort script (Peter's, `~/smolvla_grasp_test.py`) and the chain's tracker both map the overhead D415 through a
calibration made in the pixels of a reference picture, and take small camera drift out by matching every live frame
to that picture (ORB + RANSAC on the static table: ArUco sheet, tape, table edges). The script refuses a drift above
25 px, the chain above 40 px. After a knock the camera mostly ROTATES: one homography then still maps the table
(and, for a pure rotation, every height) exactly. This script measures that homography from the current view to the
current references and folds it in, so no grasp data or depth fit has to be redone:

  script  ~/ik_teacher/ref_top.jpg := the current view;  ik_teacher_calib.json H_px_to_xy := H_px_to_xy @ H(new -> old ref)
  chain   configs/calibration/top_rebase_<stamp>.json: the current view as the reference + H_new_to_base (composed with
          any earlier re-base); src/chain/perception.py TopGeometry.load_3d() uses the newest one
  twin    ~/so101-twin-modal/so101-twin/web/brickd/top_camera_3d.json (the console's twin overlay camera): the 3D camera
          pose for the new view = the table homography decomposed with the factory K (backup next to it). 2026-12-06:
          the knock turned the camera 4.6 deg (moved 5 mm); the twin overlay was ~5-10 cm off until this.

Then it checks: every captured frame matches the new references (~0 px), the table reads ~0 mm in depth, and it
writes a picture with the 5 cm table grid (robot base = red dot) next to the old reference picture.

    ~/so101-vla-env/bin/python ~/intelhack-main/so101-lab/scripts/recal_topcam.py --dry-run   # measure only
    ~/so101-vla-env/bin/python ~/intelhack-main/so101-lab/scripts/recal_topcam.py             # measure + write
    ~/so101-vla-env/bin/python ~/intelhack-main/so101-lab/scripts/recal_topcam.py --undo      # restore the last backup

If the camera points too far off (too few matching features), aim it back at the table first (the old reference
picture is printed as a path) and run again. Restart the chain afterwards: `bash ~/chain_restart.sh s4low`.
First used 2026-12-06 08:50 (camera knocked ~08:40, 75 px).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HOME = Path.home()
LAB = Path(__file__).resolve().parents[1]
IK = HOME / "ik_teacher"
TOP_SERIAL = "349222060289"                 # the overhead D415 (the script's TOP_SERIAL)
CAL_DIR = LAB / "configs/calibration"
BASE_REF = CAL_DIR / "top_ref_2026-12-05_nodepth.jpg"    # the chain's calibrated reference (top_camera_3d_2026-12-05)
MIN_SHIFT_PX = 3.0
CAM3D = CAL_DIR / "top_camera_3d_2026-12-05.json"          # the calibrated physical camera (its reference = BASE_REF)
TWIN_CAM = HOME / "so101-twin-modal/so101-twin/web/brickd/top_camera_3d.json"                          # below this the drift checks handle it: nothing to re-base

sys.path.insert(0, str(LAB))
sys.path.insert(0, str(IK))


def capture(n: int):
    """n frames as the chain's sort script sees them: colour 1920x1080 -> 1280x720 INTER_AREA (BGR), depth aligned
    to colour (metres)."""
    import pyrealsense2 as rs
    p, c = rs.pipeline(), rs.config()
    c.enable_device(TOP_SERIAL)
    c.enable_stream(rs.stream.color, 1920, 1080, rs.format.rgb8, 30)
    c.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
    try:
        prof = p.start(c)
    except RuntimeError as exc:
        sys.exit(f"overhead camera busy or missing ({exc}): stop the chain first (systemctl --user stop so101-chain)")
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    align = rs.align(rs.stream.color)
    frames, k = [], 0
    try:
        while len(frames) < n and k < 600:
            fs = p.wait_for_frames()
            k += 1
            if k < 40 or k % 20:                # auto exposure settles; frames ~0.7 s apart
                continue
            fa = align.process(fs)
            col, dep = fa.get_color_frame(), fa.get_depth_frame()
            if not col or not dep:
                continue
            small = cv2.resize(np.asanyarray(col.get_data()), (1280, 720), interpolation=cv2.INTER_AREA)
            frames.append((cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                           np.asanyarray(dep.get_data()).astype(np.float32) * scale))
    finally:
        p.stop()
    return frames


def mean_homography(Hs):
    """Average homographies by the points they map (a grid over the picture)."""
    g = np.mgrid[60:1220:40, 60:700:40].reshape(2, -1).T.astype(np.float64)
    pts = np.mean([cv2.perspectiveTransform(g.reshape(-1, 1, 2), H).reshape(-1, 2) for H in Hs], axis=0)
    H, _ = cv2.findHomography(g, pts, 0)
    return H / H[2, 2]


def current_chain_ref():
    """(reference picture, H from it to the calibrated base reference, its file) as the chain loads them now."""
    rbs = sorted(CAL_DIR.glob("top_rebase_*.json"))
    if rbs:
        r = json.loads(rbs[-1].read_text())
        return cv2.imread(str(LAB / r["reference_image"])), np.asarray(r["H_new_to_base"], float), rbs[-1]
    return cv2.imread(str(BASE_REF)), np.eye(3), None


def measure(frames, ref, shift_fn):
    out = []
    for bgr, _ in frames:
        H, moved, inl = shift_fn(ref, bgr)
        out.append((H, moved, inl))
    ok = [o for o in out if o[0] is not None]
    return ok, out


def verify_heights(bgr, depth, H_base_to_live_drift):
    """Table height (median over the picture) and the colour blobs' top heights, with the chain's geometry."""
    from src.chain.perception import TopGeometry
    from src.chain.rig_real import PREP_DIR
    from src.chain.topcam_hires import HeightMap
    g = TopGeometry.from_prep(PREP_DIR / "calib.json").load_3d()
    g.ref, g.H_base = H_base_to_live_drift
    g.align(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), force=True)
    hm = HeightMap(g._cam3d)
    vv, uu = np.mgrid[80:700:10, 40:1240:10]
    z = hm.heights(depth, np.c_[uu.ravel(), vv.ravel()], g.drift)
    z = z[np.isfinite(z)]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] > 120) & (hsv[..., 2] > 70)).astype(np.uint8)
    nlab, lab, st, cen = cv2.connectedComponentsWithStats(m)
    blobs = []
    for i in range(1, nlab):
        if 300 < st[i, 4] < 6000:
            h = hm.top_height(depth, lab == i, g.drift)
            if h is not None:
                xy = g.world(cen[i], 0.0)
                blobs.append((round(100 * float(xy[0]), 1), round(100 * float(xy[1]), 1), round(1000 * float(h), 1)))
    return float(np.median(z)) * 1000, blobs, g


def grid_picture(bgr, H_px_to_xy, path, old_ref):
    out = bgr.copy()
    Hi = np.linalg.inv(H_px_to_xy)
    for x in np.arange(0.0, 0.46, 0.05):
        for y in np.arange(-0.25, 0.26, 0.05):
            u, v = cv2.perspectiveTransform(np.array([[[x, y]]]), Hi)[0, 0]
            base = abs(x) < 1e-6 and abs(y) < 1e-6
            cv2.circle(out, (int(u), int(v)), 9 if base else 4, (0, 0, 255) if base else (0, 255, 255), -1)
    cv2.putText(out, "now + 5 cm grid (red: robot base)", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    ref = cv2.resize(old_ref, (1280, 720))
    cv2.putText(ref, "old reference", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.imwrite(str(path), np.hstack([cv2.resize(out, (800, 450)), cv2.resize(ref, (800, 450))]),
                [cv2.IMWRITE_JPEG_QUALITY, 80])


def rebased_cam3d(H_new_to_base, note: str) -> dict:
    """The physical camera's pose for the new view: H(world z=0 -> new px) = inv(H_new_to_base) @ K [r1 r2 t] of the
    calibrated camera, decomposed with its K (exact for the table plane; for a camera that mostly turned, also off it)."""
    c = json.loads(CAM3D.read_text())
    K, R = np.array(c["K"], float), np.array(c["R_world_to_cam"], float)
    t = np.array(c["t_world_to_cam"], float).ravel()
    B = np.linalg.inv(K) @ np.linalg.inv(H_new_to_base) @ K @ np.c_[R[:, 0], R[:, 1], t]
    lam = 2.0 / (np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1]))
    if (lam * B[:, 2])[2] < 0:
        lam = -lam
    r1, r2, tn = lam * B[:, 0], lam * B[:, 1], lam * B[:, 2]
    U, _, Vt = np.linalg.svd(np.c_[r1, r2, np.cross(r1, r2)])
    Rn = U @ Vt
    turn = float(np.degrees(np.arccos(np.clip((np.trace(Rn @ R.T) - 1) / 2, -1, 1))))
    moved = float(np.linalg.norm(-Rn.T @ tn + R.T @ t))
    return dict(c, R_world_to_cam=Rn.tolist(), t_world_to_cam=tn.tolist(), source=c["source"] + " | " + note,
                rebased={"turn_deg": round(turn, 2), "moved_mm": round(1000 * moved, 1)})


def write_twin(H_new_to_base, stamp, note=""):
    if not TWIN_CAM.parent.is_dir():
        print("no twin console here: skipped its camera")
        return
    cam = rebased_cam3d(H_new_to_base, f"re-based {stamp} by scripts/recal_topcam.py{note}")
    bk = TWIN_CAM.with_name(f"top_camera_3d.json.bak_{stamp}")
    if TWIN_CAM.exists() and not bk.exists():
        shutil.copy2(TWIN_CAM, bk)
    TWIN_CAM.write_text(json.dumps(cam, indent=1))
    print(f"twin overlay camera: {TWIN_CAM} (turned {cam['rebased']['turn_deg']} deg, moved {cam['rebased']['moved_mm']} mm "
          f"from the calibration; backup {bk.name}); reload the console page")


def undo():
    bks = sorted(IK.glob("backup_before_recal_*"))
    if not bks:
        sys.exit("no backup in ~/ik_teacher/backup_before_recal_*")
    bk = bks[-1]
    for f in ("ref_top.jpg", "ik_teacher_calib.json"):
        shutil.copy2(bk / f, IK / f)
    rbs = sorted(CAL_DIR.glob("top_rebase_*.json"))
    note = ""
    stamp = bk.name.removeprefix("backup_before_recal_")
    for rb in rbs:                                         # the chain re-base written with this backup
        if rb.stem.removeprefix("top_rebase_") >= stamp:
            rb.rename(rb.with_suffix(".json.undone"))
            note += f" {rb.name} -> .undone"
    print(f"restored the script's reference + map from {bk};{note or ' chain re-base unchanged'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true", help="measure and check only, write nothing")
    ap.add_argument("--force", action="store_true", help=f"re-base even below {MIN_SHIFT_PX} px")
    ap.add_argument("--undo", action="store_true", help="restore the newest backup (script) and retire its chain re-base")
    ap.add_argument("--twin-only", action="store_true", help="only write the twin's camera from the newest chain re-base")
    a = ap.parse_args()
    if a.undo:
        undo()
        return
    if a.twin_only:
        _, H, rb = current_chain_ref()
        write_twin(H, time.strftime("%Y-%m-%d_%H%M"), f" (from {rb.name})" if rb else "")
        return
    from ik_teacher_lib import view_shift as shift_script
    from src.chain.perception import view_shift as shift_chain

    stamp = time.strftime("%Y-%m-%d_%H%M")
    out_dir = HOME / "so101-data/topcam_recal" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"capturing {a.frames} frames from the overhead D415 ...")
    frames = capture(a.frames)
    for i, (bgr, dep) in enumerate(frames):
        cv2.imwrite(str(out_dir / f"top_{i}.png"), bgr)
        np.save(out_dir / f"depth_{i}.npy", dep)

    ref_s = cv2.imread(str(IK / "ref_top.jpg"))
    ref_c, H_cbase, rb_now = current_chain_ref()
    ok_s, all_s = measure(frames, ref_s, shift_script)
    ok_c, all_c = measure(frames, ref_c, shift_chain)
    for i, (s, c) in enumerate(zip(all_s, all_c)):
        print(f"  frame {i}: script ref shift {s[1] if s[1] is None else round(s[1], 1)} px ({s[2]} features), "
              f"chain ref shift {c[1] if c[1] is None else round(c[1], 1)} px ({c[2]} features)")
    if len(ok_s) < max(2, a.frames // 2) or len(ok_c) < max(2, a.frames // 2):
        cv2.imwrite(str(out_dir / "compare.jpg"), np.hstack([cv2.resize(ref_s, (640, 360)), cv2.resize(frames[0][0], (640, 360))]))
        sys.exit(f"too few frames match the references: the camera points too far off. Aim it at the table like the "
                 f"reference ({IK / 'ref_top.jpg'}; side by side: {out_dir / 'compare.jpg'}) and run again.")
    shift = float(np.median([o[1] for o in ok_s]))
    if shift < MIN_SHIFT_PX and not a.force:
        print(f"the camera is {shift:.1f} px off the reference: the drift checks handle that, nothing to do (--force to re-base)")
        return
    Hs = mean_homography([o[0] for o in ok_s])            # new view -> script reference
    Hc = mean_homography([o[0] for o in ok_c])            # new view -> current chain reference
    H_new_to_base = H_cbase @ Hc
    k = int(np.argmax([o[2] for o in all_s]))
    new_bgr = frames[k][0]

    cal_path = IK / "ik_teacher_calib.json"
    cal = json.loads(cal_path.read_text())
    H_new = np.asarray(cal["H_px_to_xy"], float) @ Hs
    spread = []
    g = np.mgrid[100:1180:60, 150:700:50].reshape(2, -1).T.astype(float)
    ref_xy = cv2.perspectiveTransform(g.reshape(-1, 1, 2), H_new).reshape(-1, 2)
    for H, _, _ in ok_s:
        xy = cv2.perspectiveTransform(g.reshape(-1, 1, 2), np.asarray(cal["H_px_to_xy"], float) @ H).reshape(-1, 2)
        spread.append(float(np.median(1000 * np.linalg.norm(xy - ref_xy, axis=1))))
    print(f"camera {shift:.1f} px off; the frames' maps agree within {max(spread):.1f} mm (median per frame)")
    z_table, blobs, _ = verify_heights(new_bgr, frames[k][1], (new_bgr, H_new_to_base))
    print(f"depth check: table {z_table:+.1f} mm (want ~0); colour blobs x, y cm, top mm: {blobs[:8]}")
    grid_picture(new_bgr, H_new, out_dir / "grid.jpg", ref_s)
    print(f"grid picture: {out_dir / 'grid.jpg'} (the red dot must sit at the arm's base)")
    if a.dry_run:
        print("dry run: nothing written")
        return

    bk = IK / f"backup_before_recal_{stamp}"
    bk.mkdir(exist_ok=True)
    for f in ("ref_top.jpg", "ik_teacher_calib.json"):
        shutil.copy2(IK / f, bk / f)
    hist = cal.get("recalibrations", [])
    if "recalibrated" in cal:                              # the first (hand-made) re-base of 2026-12-06 08:50
        hist.append(cal.pop("recalibrated"))
    hist.append({"when": stamp, "shift_px": round(shift, 1), "H_new_to_old_ref": Hs.tolist(), "backup": str(bk)})
    cal["H_px_to_xy"], cal["recalibrations"] = H_new.tolist(), hist
    cv2.imwrite(str(IK / "ref_top.jpg"), new_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cal_path.write_text(json.dumps(cal, indent=1))
    ref_name = f"top_ref_{stamp}_rebase.png"
    cv2.imwrite(str(CAL_DIR / ref_name), new_bgr)
    (CAL_DIR / f"top_rebase_{stamp}.json").write_text(json.dumps({
        "reference_image": f"configs/calibration/{ref_name}", "H_new_to_base": H_new_to_base.tolist(),
        "base_reference": str(BASE_REF.relative_to(LAB)), "previous": rb_now.name if rb_now else None, "when": stamp,
        "shift_px": round(shift, 1), "note": "scripts/recal_topcam.py: drift = H_new_to_base @ H(live -> reference_image)"},
        indent=1))
    ref2 = cv2.imread(str(IK / "ref_top.jpg"))
    res = [shift_script(ref2, b)[1] for b, _ in frames]
    print(f"written: script reference + map (backup {bk}), chain re-base top_rebase_{stamp}.json; "
          f"frames vs the new reference: {[None if r is None else round(r, 2) for r in res]} px")
    write_twin(H_new_to_base, stamp)
    print("restart the chain: bash ~/chain_restart.sh s4low")


if __name__ == "__main__":
    main()
