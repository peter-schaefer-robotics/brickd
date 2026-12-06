"""Re-base the overhead camera after a knock: the core of scripts/recal_topcam.py, importable.

Used by the CLI (scripts/recal_topcam.py: opens the camera itself, chain stopped) and by the chain server's
POST /api/recalibrate (the chain's own live frames, then hot-reloaded into the running sort script's map and the
tracker). See the CLI's docstring for the method: one homography from the current view to the current references
(ORB + RANSAC on the static table), folded into

  script  ~/ik_teacher/ref_top.jpg := the current view;  ik_teacher_calib.json H_px_to_xy := H_px_to_xy @ H(new -> old ref)
  chain   configs/calibration/top_rebase_<stamp>.json (new reference picture + H_new_to_base)
  twin    ~/so101-twin-modal/so101-twin/web/brickd/top_camera_3d.json (the console's twin overlay camera)

measure() computes everything and writes nothing; write() writes the files (with backups); apply_live() puts the new
calibration into running objects (the script's FittedTopView, the tracker's TopGeometry).
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

HOME = Path.home()
LAB = Path(__file__).resolve().parents[2]
MIN_SHIFT_PX = 3.0                          # below this the drift checks handle it: nothing to re-base


class RecalError(RuntimeError):
    """The re-base was refused (camera off the table, too few features); `picture` (BGR) shows why, if any."""

    def __init__(self, msg, picture=None):
        super().__init__(msg)
        self.picture = picture


@dataclass
class Paths:
    lab: Path = LAB
    ik: Path = HOME / "ik_teacher"
    twin_cam: Path = HOME / "so101-twin-modal/so101-twin/web/brickd/top_camera_3d.json"
    cal_dir: Path = field(default=None)
    base_ref: Path = field(default=None)
    cam3d: Path = field(default=None)

    def __post_init__(self):
        self.lab, self.ik, self.twin_cam = Path(self.lab), Path(self.ik), Path(self.twin_cam)
        self.cal_dir = Path(self.cal_dir) if self.cal_dir else self.lab / "configs/calibration"
        # the chain's calibrated reference (top_camera_3d_2026-12-05) and the calibrated physical camera
        self.base_ref = Path(self.base_ref) if self.base_ref else self.cal_dir / "top_ref_2026-12-05_nodepth.jpg"
        self.cam3d = Path(self.cam3d) if self.cam3d else self.cal_dir / "top_camera_3d_2026-12-05.json"

    @property
    def calib(self) -> Path:
        return self.ik / "ik_teacher_calib.json"

    @property
    def ref_top(self) -> Path:
        return self.ik / "ref_top.jpg"


def shift_fns():
    """(script's view_shift, chain's view_shift): ik_teacher_lib's if importable (the same method), else the chain's."""
    from src.chain.perception import view_shift as shift_chain
    ik = str(Paths().ik)
    if ik not in sys.path:
        sys.path.append(ik)
    try:
        from ik_teacher_lib import view_shift as shift_script
    except Exception:
        shift_script = shift_chain
    return shift_script, shift_chain


def mean_homography(Hs):
    """Average homographies by the points they map (a grid over the picture)."""
    g = np.mgrid[60:1220:40, 60:700:40].reshape(2, -1).T.astype(np.float64)
    pts = np.mean([cv2.perspectiveTransform(g.reshape(-1, 1, 2), H).reshape(-1, 2) for H in Hs], axis=0)
    H, _ = cv2.findHomography(g, pts, 0)
    return H / H[2, 2]


def current_chain_ref(paths: Paths = None):
    """(reference picture, H from it to the calibrated base reference, its file) as the chain loads them now."""
    paths = paths or Paths()
    rbs = sorted(paths.cal_dir.glob("top_rebase_*.json"))
    if rbs:
        r = json.loads(rbs[-1].read_text())
        return cv2.imread(str(paths.lab / r["reference_image"])), np.asarray(r["H_new_to_base"], float), rbs[-1]
    return cv2.imread(str(paths.base_ref)), np.eye(3), None


def measure_frames(frames, ref, shift_fn):
    """[(H new -> ref or None, shift px, features)] per frame, and the ones that matched."""
    out = [shift_fn(ref, bgr) for bgr, _ in frames]
    return [o for o in out if o[0] is not None], out


def verify_heights(bgr, depth, ref_and_H_base):
    """Table height (median over the picture, mm) and the colour blobs' top heights, with the chain's geometry."""
    from src.chain.perception import TopGeometry
    from src.chain.rig_real import PREP_DIR
    from src.chain.topcam_hires import HeightMap
    g = TopGeometry.from_prep(PREP_DIR / "calib.json").load_3d()
    g.ref, g.H_base = ref_and_H_base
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


def _draw_grid(bgr, H_px_to_xy, colour=(0, 255, 255)):
    out = bgr.copy()
    Hi = np.linalg.inv(H_px_to_xy)
    for x in np.arange(0.0, 0.46, 0.05):
        for y in np.arange(-0.25, 0.26, 0.05):
            u, v = cv2.perspectiveTransform(np.array([[[x, y]]]), Hi)[0, 0]
            if not (np.isfinite(u) and np.isfinite(v) and -1e4 < u < 1e4 and -1e4 < v < 1e4):
                continue
            base = abs(x) < 1e-6 and abs(y) < 1e-6
            cv2.circle(out, (int(u), int(v)), 9 if base else 4, (0, 0, 255) if base else colour, -1)
    return out


def grid_picture(bgr, H_px_to_xy, path, old_ref):
    """The CLI's check picture: now + 5 cm table grid (robot base = red dot) | the old reference picture."""
    out = _draw_grid(bgr, H_px_to_xy)
    cv2.putText(out, "now + 5 cm grid (red: robot base)", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    ref = cv2.resize(old_ref, (1280, 720))
    cv2.putText(ref, "old reference", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.imwrite(str(path), np.hstack([cv2.resize(out, (800, 450)), cv2.resize(ref, (800, 450))]),
                [cv2.IMWRITE_JPEG_QUALITY, 80])


def before_after_picture(bgr, H_old, H_new, shift_px) -> np.ndarray:
    """BGR 1280x360: the current view with the 5 cm table grid of the OLD map (where the arm would have reached) |
    with the NEW map (red dot = robot base; it must sit on the arm's base)."""
    a = _draw_grid(bgr, H_old, (0, 140, 255))
    b = _draw_grid(bgr, H_new)
    for img, text in ((a, f"before: old map ({shift_px:.0f} px off)"), (b, "after: re-based map")):
        cv2.putText(img, text, (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(img, text, (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    return np.hstack([cv2.resize(a, (640, 360), interpolation=cv2.INTER_AREA),
                      cv2.resize(b, (640, 360), interpolation=cv2.INTER_AREA)])


def rebased_cam3d(H_new_to_base, note: str, paths: Paths = None) -> dict:
    """The physical camera's pose for the new view: H(world z=0 -> new px) = inv(H_new_to_base) @ K [r1 r2 t] of the
    calibrated camera, decomposed with its K (exact for the table plane; for a camera that mostly turned, also off it)."""
    paths = paths or Paths()
    c = json.loads(paths.cam3d.read_text())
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
    return dict(c, R_world_to_cam=Rn.tolist(), t_world_to_cam=tn.tolist(), source=c.get("source", "") + " | " + note,
                rebased={"turn_deg": round(turn, 2), "moved_mm": round(1000 * moved, 1)})


def write_twin(H_new_to_base, stamp, note="", paths: Paths = None, by="scripts/recal_topcam.py") -> dict | None:
    """The twin console's camera for the new view (backup next to it). None if there is no twin console here."""
    paths = paths or Paths()
    if not paths.twin_cam.parent.is_dir():
        return None
    cam = rebased_cam3d(H_new_to_base, f"re-based {stamp} by {by}{note}", paths)
    bk = paths.twin_cam.with_name(f"top_camera_3d.json.bak_{stamp}")
    if paths.twin_cam.exists() and not bk.exists():
        shutil.copy2(paths.twin_cam, bk)
    paths.twin_cam.write_text(json.dumps(cam, indent=1))
    return {"path": str(paths.twin_cam), "backup": str(bk), **cam["rebased"]}


def measure(frames, paths: Paths = None, shift_script=None, shift_chain=None, *, ref_script=None, H_script=None,
            ref_chain=None, H_chain_base=None, min_frames=None, check_depth=True) -> dict:
    """Everything recal computes, nothing written. frames = [(bgr 1280x720, depth m or None)].

    ref_script/H_script (the script's reference picture and H_px_to_xy) and ref_chain/H_chain_base (the tracker's
    reference and H_base) default to the files; the chain passes its running objects' values.
    Raises RecalError when too few frames match the references. Returns a dict (see the keys below)."""
    paths = paths or Paths()
    if shift_script is None or shift_chain is None:
        s, c = shift_fns()
        shift_script, shift_chain = shift_script or s, shift_chain or c
    if ref_script is None:
        ref_script = cv2.imread(str(paths.ref_top))
    if H_script is None:
        H_script = np.asarray(json.loads(paths.calib.read_text())["H_px_to_xy"], float)
    H_script = np.asarray(H_script, float)
    ref_c_file, H_c_file, rb_now = current_chain_ref(paths)
    ref_chain = ref_c_file if ref_chain is None else ref_chain
    H_chain_base = H_c_file if H_chain_base is None else np.asarray(H_chain_base, float)
    if ref_script is None or ref_chain is None:
        raise RecalError("no reference picture to compare with (script's ref_top.jpg or the chain's reference)")
    n = len(frames)
    need = max(2, n // 2) if min_frames is None else min_frames
    ok_s, all_s = measure_frames(frames, ref_script, shift_script)
    if ref_chain is ref_script or (ref_chain.shape == ref_script.shape and np.array_equal(ref_chain, ref_script)):
        ok_c, all_c = ok_s, all_s                         # one reference picture (after a live re-base): same method
    else:
        ok_c, all_c = measure_frames(frames, ref_chain, shift_chain)
    per_frame = [{"script_px": None if s[1] is None else round(s[1], 1), "script_features": s[2],
                  "chain_px": None if c[1] is None else round(c[1], 1), "chain_features": c[2]}
                 for s, c in zip(all_s, all_c)]
    if len(ok_s) < need or len(ok_c) < need:
        best = max([o[2] for o in all_s] + [0])
        pic = np.hstack([cv2.resize(ref_script, (640, 360)), cv2.resize(frames[0][0], (640, 360))]) if frames else None
        if pic is not None:
            for x, text in ((14, "reference: aim the camera like this"), (654, "now")):
                cv2.putText(pic, text, (x, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        raise RecalError(f"The camera points too far off the table: only {min(len(ok_s), len(ok_c))} of {n} frames "
                         f"match the reference (best {best} matching features, need 40). Aim it back at the table "
                         f"like the reference picture and try again.", pic)
    shift = float(np.median([o[1] for o in ok_s]))
    Hs = mean_homography([o[0] for o in ok_s])            # new view -> script reference
    Hc = mean_homography([o[0] for o in ok_c])            # new view -> current chain reference
    H_new_to_base = H_chain_base @ Hc
    k = int(np.argmax([o[2] for o in all_s]))
    new_bgr = frames[k][0]
    H_new = H_script @ Hs
    g = np.mgrid[100:1180:60, 150:700:50].reshape(2, -1).T.astype(float)
    ref_xy = cv2.perspectiveTransform(g.reshape(-1, 1, 2), H_new).reshape(-1, 2)
    spread = []
    for H, _, _ in ok_s:
        xy = cv2.perspectiveTransform(g.reshape(-1, 1, 2), H_script @ H).reshape(-1, 2)
        spread.append(float(np.median(1000 * np.linalg.norm(xy - ref_xy, axis=1))))
    # how far the arm's map was off on this view before (old map without drift correction vs the new one), median mm
    old_xy = cv2.perspectiveTransform(g.reshape(-1, 1, 2), H_script).reshape(-1, 2)
    map_off_mm = float(np.median(1000 * np.linalg.norm(old_xy - ref_xy, axis=1)))
    depth = frames[k][1] if frames[k][1] is not None else next((d for _, d in frames if d is not None), None)
    z_table, blobs = None, []
    if check_depth and depth is not None:
        try:
            z_table, blobs, _ = verify_heights(new_bgr, depth, (new_bgr, H_new_to_base))
        except Exception as exc:                          # the check only reports; it never blocks the re-base
            blobs = [f"depth check failed: {type(exc).__name__}: {exc}"]
    return {"shift_px": shift, "frames_used": len(ok_s), "frames": n, "per_frame": per_frame,
            "features": int(np.median([o[2] for o in ok_s])), "frames_agree_mm": max(spread), "map_off_mm": map_off_mm,
            "table_mm": z_table, "blobs": blobs, "H_new_to_script_ref": Hs, "H_new_to_chain_ref": Hc,
            "H_new_to_base": H_new_to_base, "H_px_to_xy_old": H_script, "H_px_to_xy": H_new, "new_bgr": new_bgr,
            "ref_script": ref_script, "rebase_previous": rb_now, "picture": before_after_picture(new_bgr, H_script, H_new, shift)}


def write(m: dict, stamp: str = None, paths: Paths = None, by="scripts/recal_topcam.py", twin=True) -> dict:
    """Write the measured re-base (backups first): the script's reference + map, the chain's top_rebase_<stamp>.json,
    the twin's camera. Returns the paths written."""
    paths = paths or Paths()
    stamp = stamp or time.strftime("%Y-%m-%d_%H%M%S")
    cal = json.loads(paths.calib.read_text())
    bk = paths.ik / f"backup_before_recal_{stamp}"
    bk.mkdir(exist_ok=True)
    for f in ("ref_top.jpg", "ik_teacher_calib.json"):
        if (paths.ik / f).exists():
            shutil.copy2(paths.ik / f, bk / f)
    hist = cal.get("recalibrations", [])
    if "recalibrated" in cal:                              # the first (hand-made) re-base of 2026-12-06 08:50
        hist.append(cal.pop("recalibrated"))
    hist.append({"when": stamp, "shift_px": round(m["shift_px"], 1), "H_new_to_old_ref": m["H_new_to_script_ref"].tolist(),
                 "backup": str(bk), "by": by})
    cal["H_px_to_xy"], cal["recalibrations"] = m["H_px_to_xy"].tolist(), hist
    cv2.imwrite(str(paths.ref_top), m["new_bgr"], [cv2.IMWRITE_JPEG_QUALITY, 95])
    paths.calib.write_text(json.dumps(cal, indent=1))
    ref_name = f"top_ref_{stamp}_rebase.png"
    cv2.imwrite(str(paths.cal_dir / ref_name), m["new_bgr"])
    rb = paths.cal_dir / f"top_rebase_{stamp}.json"
    prev = m.get("rebase_previous")
    try:
        base_rel = str(paths.base_ref.relative_to(paths.lab))
    except ValueError:
        base_rel = str(paths.base_ref)
    rb.write_text(json.dumps({
        "reference_image": f"{paths.cal_dir.relative_to(paths.lab)}/{ref_name}", "H_new_to_base": m["H_new_to_base"].tolist(),
        "base_reference": base_rel, "previous": prev.name if prev else None, "when": stamp,
        "shift_px": round(m["shift_px"], 1), "by": by,
        "note": "drift = H_new_to_base @ H(live -> reference_image)"}, indent=1))
    out = {"backup": str(bk), "ref_top": str(paths.ref_top), "calib": str(paths.calib), "rebase": str(rb),
           "reference_image": str(paths.cal_dir / ref_name), "twin": None}
    if twin:
        out["twin"] = write_twin(m["H_new_to_base"], stamp, "", paths, by)
    return out


def apply_live(m: dict, view=None, geom=None, live_rgb=None) -> dict:
    """Put the new calibration into running objects, no restart: the sort script's FittedTopView (`ref`, `map.H0`)
    and the tracker's TopGeometry (`ref`, `H_base`, re-aligned on `live_rgb`). Returns what was updated."""
    done = {"script_map": False, "tracker": False}
    new_bgr = m["new_bgr"].copy()
    if view is not None and hasattr(view, "map"):
        H = np.asarray(m["H_px_to_xy"], float)
        view.ref = new_bgr
        view.map.H0 = H.copy()
        if isinstance(getattr(view.map, "c", None), dict):
            view.map.c["H_px_to_xy"] = H.tolist()
        view.map.set_shift(np.eye(3))                      # the live view IS the reference now
        if hasattr(view, "T"):
            view.H_td = np.linalg.inv(view.T) @ view.map.H
        done["script_map"] = True
    if geom is not None:
        geom.ref = new_bgr
        geom.H_base = np.asarray(m["H_new_to_base"], float).copy()
        geom.drift = geom.H_base.copy()
        geom.drift_error = ""
        if live_rgb is not None:
            geom.align(live_rgb, force=True)
        geom.source = getattr(geom, "source", "") + " + live re-base"
        done["tracker"] = True
        done["tracker_drift_px"] = round(float(getattr(geom, "drift_px", 0.0) or 0.0), 2)
    return done


def live_frames(rig, n: int = 6, gap_s: float = 0.25, timeout_s: float = 10.0, depth_max_age_s: float = 3.0):
    """n fresh overhead frames (BGR 1280x720, taken after this call) from the running chain's 30 fps reader
    (rig.cams.pipe.newest(), RGB) + the latest aligned depth (rig._depth), without opening the camera again."""
    pipe = getattr(getattr(rig, "cams", None), "pipe", None)
    if not hasattr(pipe, "newest"):
        raise RecalError("this chain has no live overhead camera (no camera reader)")
    frames, last, t0 = [], pipe.newest(), time.time()
    while len(frames) < n and time.time() - t0 < timeout_s:
        time.sleep(gap_s)
        f = pipe.newest()
        if f is None or f is last:
            continue
        last = f
        frames.append(cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2BGR))
    if len(frames) < max(2, n // 2):
        raise RecalError(f"the overhead camera sent only {len(frames)} new pictures in {timeout_s:.0f} s: is it connected?")
    depth = getattr(rig, "_depth", None)
    if depth is None or time.time() - float(getattr(rig, "_hi_t", 0.0) or 0.0) > depth_max_age_s:
        depth = None
    return [(bgr, depth) for bgr in frames]


def live_recalibrate(rig, n: int = 6, force: bool = False, dry_run: bool = False, paths: Paths = None,
                     by: str = "chain POST /api/recalibrate") -> dict:
    """The whole re-base on a running chain: frames from its reader, measured against the references its running
    objects use (the script's map `rig.view`, the tracker `rig._fits.geom`), files written (backups) and the new
    calibration put into those objects. Raises RecalError. Returns a JSON-able dict + 'picture' (BGR)."""
    paths = paths or Paths()
    t0 = time.time()
    frames = live_frames(rig, n)
    view = getattr(rig, "view", None)
    geom = getattr(getattr(rig, "_fits", None), "geom", None)
    vmap = getattr(view, "map", None)
    m = measure(frames, paths, ref_script=getattr(view, "ref", None), H_script=getattr(vmap, "H0", None),
                ref_chain=getattr(geom, "ref", None), H_chain_base=getattr(geom, "H_base", None))
    out = {"ok": True, "changed": False, "dry_run": dry_run, "shift_px": round(m["shift_px"], 1),
           "map_off_mm": round(m["map_off_mm"], 1), "frames_agree_mm": round(m["frames_agree_mm"], 1),
           "frames_used": m["frames_used"], "frames": m["frames"], "features": m["features"],
           "table_mm": None if m["table_mm"] is None else round(m["table_mm"], 1), "blobs": m["blobs"][:8],
           "per_frame": m["per_frame"], "picture": m["picture"], "paths": None, "twin": None, "live": None}
    if m["shift_px"] < MIN_SHIFT_PX and not force:
        out["message"] = (f"The camera is only {m['shift_px']:.1f} px off its reference: the drift check handles that, "
                          f"nothing to recalibrate.")
    elif not dry_run:
        stamp = time.strftime("%Y-%m-%d_%H%M%S")
        w = write(m, stamp, paths, by=by)
        live_rgb = cv2.cvtColor(frames[-1][0], cv2.COLOR_BGR2RGB)
        out["live"] = apply_live(m, view, geom, live_rgb)
        s, _ = shift_fns()
        after = s(m["new_bgr"], frames[-1][0])[1]
        out.update(changed=True, paths={k: v for k, v in w.items() if k != "twin"}, twin=w["twin"],
                   after_px=None if after is None else round(float(after), 2))
        tw = w["twin"]
        out["message"] = (f"Camera recalibrated: it was {m['shift_px']:.0f} px off ({m['map_off_mm']:.0f} mm on the "
                          f"table), now {out['after_px']} px; frames agree within {m['frames_agree_mm']:.1f} mm"
                          + (f", table {m['table_mm']:+.1f} mm in depth" if m["table_mm"] is not None else "")
                          + (f", twin camera {tw['turn_deg']} deg from the calibration" if tw else "") + ".")
        cold = [n for k, n in (("script_map", "the sort script's map"), ("tracker", "the tracker")) if not out["live"][k]]
        if cold:
            out["message"] += f" Files written, but {' and '.join(cold)} was not running: it loads them at the next start."
    else:
        out["message"] = f"Dry run: the camera is {m['shift_px']:.1f} px off; nothing written."
    out["seconds"] = round(time.time() - t0, 1)
    return out
