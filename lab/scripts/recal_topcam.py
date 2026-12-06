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
picture is printed as a path) and run again. Restart the chain afterwards: `bash ~/chain_restart.sh grabplus`.
With the chain RUNNING, use its "Recalibrate camera" button instead (POST /api/recalibrate: the same computation
on the chain's own live frames, hot-reloaded, no restart). The core lives in src/chain/topcam_recal.py.
First used 2026-12-06 08:50 (camera knocked ~08:40, 75 px).
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HOME = Path.home()
LAB = Path(__file__).resolve().parents[1]
TOP_SERIAL = "349222060289"                 # the overhead D415 (the script's TOP_SERIAL)

sys.path.insert(0, str(LAB))
from src.chain import topcam_recal as R  # noqa: E402  (the core, shared with the chain's POST /api/recalibrate)

P = R.Paths()
IK, CAL_DIR, MIN_SHIFT_PX = P.ik, P.cal_dir, R.MIN_SHIFT_PX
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


def write_twin(H_new_to_base, stamp, note=""):
    tw = R.write_twin(H_new_to_base, stamp, note, P)
    if tw is None:
        print("no twin console here: skipped its camera")
        return
    print(f"twin overlay camera: {tw['path']} (turned {tw['turn_deg']} deg, moved {tw['moved_mm']} mm "
          f"from the calibration; backup {Path(tw['backup']).name}); reload the console page")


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
        _, H, rb = R.current_chain_ref(P)
        write_twin(H, time.strftime("%Y-%m-%d_%H%M"), f" (from {rb.name})" if rb else "")
        return
    shift_script, _ = R.shift_fns()

    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    out_dir = HOME / "so101-data/topcam_recal" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"capturing {a.frames} frames from the overhead D415 ...")
    frames = capture(a.frames)
    for i, (bgr, dep) in enumerate(frames):
        cv2.imwrite(str(out_dir / f"top_{i}.png"), bgr)
        np.save(out_dir / f"depth_{i}.npy", dep)
    try:
        m = R.measure(frames, P)
    except R.RecalError as exc:
        if exc.picture is not None:
            cv2.imwrite(str(out_dir / "compare.jpg"), exc.picture)
        sys.exit(f"{exc} (reference: {IK / 'ref_top.jpg'}; side by side: {out_dir / 'compare.jpg'})")
    for i, f in enumerate(m["per_frame"]):
        print(f"  frame {i}: script ref shift {f['script_px']} px ({f['script_features']} features), "
              f"chain ref shift {f['chain_px']} px ({f['chain_features']} features)")
    shift = m["shift_px"]
    if shift < MIN_SHIFT_PX and not a.force:
        print(f"the camera is {shift:.1f} px off the reference: the drift checks handle that, nothing to do (--force to re-base)")
        return
    print(f"camera {shift:.1f} px off; the frames' maps agree within {m['frames_agree_mm']:.1f} mm (median per frame)")
    if m["table_mm"] is not None:
        print(f"depth check: table {m['table_mm']:+.1f} mm (want ~0); colour blobs x, y cm, top mm: {m['blobs'][:8]}")
    R.grid_picture(m["new_bgr"], m["H_px_to_xy"], out_dir / "grid.jpg", m["ref_script"])
    cv2.imwrite(str(out_dir / "before_after.jpg"), m["picture"], [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"grid picture: {out_dir / 'grid.jpg'} (the red dot must sit at the arm's base); before/after: "
          f"{out_dir / 'before_after.jpg'}")
    if a.dry_run:
        print("dry run: nothing written")
        return
    w = R.write(m, stamp, P, twin=False)
    ref2 = cv2.imread(str(IK / "ref_top.jpg"))
    res = [shift_script(ref2, b)[1] for b, _ in frames]
    print(f"written: script reference + map (backup {w['backup']}), chain re-base {Path(w['rebase']).name}; "
          f"frames vs the new reference: {[None if r is None else round(r, 2) for r in res]} px")
    write_twin(m["H_new_to_base"], stamp)
    print("restart the chain: bash ~/chain_restart.sh grabplus  (or press 'Recalibrate camera' on the running chain instead)")


if __name__ == "__main__":
    main()
