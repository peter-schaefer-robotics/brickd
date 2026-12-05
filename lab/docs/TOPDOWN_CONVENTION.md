# Top-down view, markers and camera/robot calibration: the convention and its traps

**Read this when a real-data model "almost" reaches the brick, a real eval is worse than sim for no visible reason, or
markers and bricks don't line up.** Every item below has already happened once (2026-12-05).
Code: `src/sim/real_align.py` (section "top-down convention"). Tests: `tests/test_topdown_convention.py`.
Visual check: `python scripts/check_topdown_sim_vs_real.py` (sim vs real canonical view, same joint state).

## The convention (sim and real must match)
1. **Canonical top view = the table plane z=0 seen straight down**, 480×480 px over `TOPDOWN_X_RANGE × TOPDOWN_Y_RANGE`
   (robot base at the right edge). Sim: render the angled top camera, then `warp_top_down` (z=0). Real: `topdown_warp(rgb, cam)`
   with the calibrated camera. Nothing else may produce a top view for training or eval.
2. **Anything above the table leans away from the camera in that view.** That is correct and identical in sim and real.
   With the rig camera (C ≈ (0.36, 0.44, 0.53) m), a DUPLO top (19.2 mm) shifts by 13–28 mm (17–37 mm in a bin), and the
   gripper at 10 cm by 8–17 cm. `naive_lean_m(xy, z, cam)` gives the number for any point.
3. **A marker is the brick's TRUE world xy** (body centre = footprint centre): `world_to_topdown_pixel(xy)`. That's what sim draws.
   Never put a marker on the centroid of the brick's blob in a warped image: the blob is the top plus the leaning sides,
   and its centroid sits about half a lean (7–14 mm) outward.
   - blob found in the raw image → `marker_from_raw_blob(uv, cam)`
   - blob found in a z=0 top-down image → `marker_from_topdown_blob(uv, cam)`
   - FK point → `world_to_topdown_pixel(fk_xy)`, but only with the right follower calibration, joint offsets and lag (below).
4. **Only the camera centre shapes the canonical view.** Orientation and FOV are just another homography of the same plane.
   The sim renders 4:3 and the real D415 records 16:9, so the sim camera keeps the real centre `C_world` but aims at the
   window centre with a FOV that covers the window (`sim_render` in the calibration json). Copying the real fovy/look-at
   into the 4:3 sim camera loses part of the window.

## Traps that already bit us
| Trap | Symptom | Rule |
|---|---|---|
| **Homography fitted on brick blobs** (blob centroid ↔ FK grasp xy: `prep_real_session.py`, the build-68 affine) | Markers sit right on the bricks in real, but the warped table is shifted ~half a lean versus sim; sim marker-to-brick geometry differs from real by ~1 cm | Such a fit is the plane z≈`BLOB_PLANE_Z` (9.6 mm), not the table. Use `camera_from_blob_homography(H, size)`, then `topdown_H_raw(cam, 0)` / `topdown_warp`. `test_blob_homography_is_not_the_table_and_the_fix` shows the shift. |
| **Wrong follower calibration for FK** | FK grasp points cm off; self-calibration inconsistent (116/267 inliers) | `rad_from_m100(a, cal_path)` with the calibration the data was RECORDED with. Build-68 (02:00–04:00): `follower_arm_2026-12-05.json` (default). Everything after the 14:12 recalibration (Studio 1280×720 sessions): `follower_arm_2026-12-05_1412.json`. |
| **Per-calibration joint zero error** | FK vs image disagrees by 1–3 cm, worse far from the base | Each LeRobot calibration has its own "middle" pose. Fitted for the 14:12 calibration: elbow +5.1°, wrist_flex −2.5°, wrist_roll +3.8° (`joint_zero_offsets_deg` in `configs/calibration/top_camera_studio_2026-12-05.json`). Add them before FK when exact positions matter. |
| **Video lags the joint state** | Moving-arm FK vs image off by cm | Video frame k matches state k−2 (~67 ms, `video_lag_frames`). Irrelevant for static grasp/release points, essential for anything during motion. |
| **Camera moved between sessions** | Markers/FK off by a near-constant shift (build-68: ~6 cm) | Calibrate per session (`scripts/brick_tex3d_studio.py calib`, or the blob homography in prep) and watch the per-episode residuals for jumps. |
| **Focal length not observable from a planar fit** | A single-view fit returned f = 864 px (build-68) or anything in 700–1400 px; arm/heights wrong while table-level points fit | Fix f from the cleanest calibration (`camera_from_blob_homography` uses the rig file). The current rig f = 801 px is itself uncertain (datasheet ~925 px at 1280×720). `check_topdown_sim_vs_real.py` still shows the arm (10–25 cm up) 2–5 cm apart between sim and real while the table matches: suspect f / camera height first. Settle it with the depth session or a known-height target. |
| **Held brick ≠ `gripperframe`** | Carried-brick positions ~1 cm off | The brick centre sits ~10 mm below and 8 mm beside the `gripperframe` site (`held_brick_offset_m`). |

## Status of existing data and models (2026-12-05)
- `build68_top_warp` / `build68_markers` (build-68, `pi05_real_pp28`): the blob-plane warp (trap 1). Kept unchanged on purpose,
  because pp28 was trained on it and its eval must match. Do not use it for new datasets.
- `scripts/prep_real_session.py` (real v3 prep, owned by the "Training" session): fits its homography on blobs and uses the
  default (01:52) follower calibration for the 14:12 sessions. Its markers come out at the true xy, but its warped image is
  the blob plane, and its FK points miss the calibration and offsets. Needs the change in "How to fix a prep script" before `build_full`.
- Sim top camera (`build_aligned_cfg`, `nominal_top_calibration`): now follows `configs/calibration/top_camera_studio_2026-12-05.json`
  (old pose kept as `LEGACY_TOP_*`). Sim data generated before 2026-12-05 evening used the legacy pose.

## How to fix a prep script (blob homography → convention)
```python
from src.sim.real_align import camera_from_blob_homography, topdown_H_raw, marker_from_raw_blob, rad_from_m100
cam = camera_from_blob_homography(H_world_to_raw, (w_raw, h_raw))   # H fitted blob centroid <-> FK xy
H_raw_to_topdown = topdown_H_raw(cam, 0.0)                          # warp THIS (table plane), not W2T @ inv(H)
src_uv = marker_from_raw_blob(blob_centroid_raw, cam)               # marker at the brick's true xy
q = rad_from_m100(state, "configs/calibration/follower_arm_2026-12-05_1412.json")   # sessions after 14:12
```
