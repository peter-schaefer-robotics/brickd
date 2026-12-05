# Top camera to robot: calibration updated (5 Dec 2026, evening)

**The top-camera homography from 09:46 is wrong for the arm's current calibration. Do not use it to place the
gripper.** Use the map fitted to the recorded grasps instead (below).

## Wrong: the 09:46 homography

- Files on the robot laptop: `~/so101-lab/calibration/latest_top_homography.json` (= `top_homography_2026-12-05.json`),
  made with `scripts/calibrate_top_homography.py` from six gripper touches.
- It was fitted under the morning follower calibration (`follower_arm_2026-12-05.json`). The follower was calibrated
  again at 14:06/14:12 (`latest_follower_arm.json`, the calibration of all recordings since, NoDepth_1705 included).
  The servos' homing offsets changed: shoulder lift -33, wrist flex +86, wrist roll +1034 ticks.
- Against 78 recorded grasps of NoDepth_1705 (where the gripper really closed on the brick) it puts bricks 53 mm off
  (median; about -45 mm in x, +27 mm in y, almost constant). Converting its touch samples to today's homing offsets
  does not repair it: that refit is off by about as much.
- On the arm (grasp test, 21:03): the IK start went to where this map put the brick, about 5 cm short of the brick.

## Right: the map fitted to the operators' grasps

- `scripts/ik_teacher_calib.json` in this repo; on the robot laptop `~/ik_teacher/ik_teacher_calib.json`.
- Top camera pixel (1280x720) -> FK xy in metres (calibration `latest_follower_arm.json`, the runner's kinematics:
  `so101.xml`, tick 2047 = 0 rad, site `gripperframe`) at the brick-top plane. 6 mm median error against the 78
  grasps, which is their own scatter. Made by `scripts/ik_teacher_calib.py` from the recordings.
- Load it with `scripts/ik_teacher_lib.py`: `FittedTopView` (same interface as `ik_start.TopView`) or `TopMap`.
  `FittedTopView` also takes out the top camera's drift (2-8 px seen today) against the reference picture
  `~/ik_teacher/ref_top.jpg` (on the laptop only; a real photo, so not in git).
- Checked on the arm's own picture at the 21:03 start: with this map the brick's outline lies on the brick and the
  gripper's FK position on the real jaws; the 09:46 map puts the brick next to the gripper.
- Used by default in `scripts/smolvla_grasp_test.py` (`--map fitted`; `--map old` and `--map refit` for comparison)
  and drawn live by its web view `scripts/arm_view.py` (port 8790 on the laptop).

## When to redo it

If the top camera is moved or the follower is calibrated again, the map no longer fits: refit it with
`scripts/ik_teacher_calib.py` on grasps recorded after the change (or a new touch calibration done under the
calibration in use). A quick check: in the web view the green brick outline must sit on the brick and the yellow
gripper mark on the jaws.
