# Our models in Physical AI Studio

State on 2026-12-06, robot laptop, Studio project "SO 101".

## What Studio takes

Studio imports only its own model format: a folder with `model.ckpt` (the Lightning checkpoint it loads to export
or train further) and `exports/<backend>/manifest.json` (`format: policy_package`, what its runtime runs), through
`physicalai-studio models import-dir` (local folder) or `physicalai-studio hf model import` (Hugging Face). There is
no upload in the UI and no slot for anything but robot policies (ACT, SmolVLA, Pi0.5, MolmoAct2, ...).

Its runtime feeds a model the cameras its export names: `images.top` reads the camera "top", a one-camera export
(`images`) reads the environment's first camera, and a camera the environment lacks makes the model not fit it
(`runtime_session/model.py`, `model_inputs`). The image size is not checked; the model resizes itself.

## Converting our LeRobot SmolVLAs

All our SmolVLAs are LeRobot `pretrained_model` folders. `scripts/studio_import_smolvla.py` converts one inside
Studio's container (CPU only), `scripts/studio_import_models.sh` runs it for folders in `~/so101-models`
(`CHECK_ONLY=1` converts and checks without registering):

```bash
~/studio_import_models.sh peter_smolvla_pathA_filtered_step6000 grabplus_latest
```

- **Path A layout** (real data, camera1 = top, camera2 = hand, m100 units): loaded as Studio's SmolVLA with top and
  hand on the trained slots.
- **Simulation layout** (s4 and what was trained on from it: hand camera only, 256x192, joints in the simulator's
  radians): the unit change of `smolvla_grasp_test.py` (`m100_to_sim`: joint zero at tick 2047, the follower
  calibration, gripper laid onto -0.17..1.745 rad) is affine per joint, so it is folded exactly into the
  normalisation of the state and the action. The Studio model takes and returns m100 like everything else in Studio.
  The fold uses the follower calibration `latest_follower_arm.json` of 2026-12-05 14:12: **after a recalibration,
  import these again.**
- Both: the image features are named after Studio's cameras at the real resolution (top 3x720x1280, hand
  3x480x640), a chunk is compared with LeRobot on a real frame of the path A data (same zero start noise; for a
  simulation checkpoint LeRobot gets the radians and the 256x192 picture, as in `~/grasp`), `model.ckpt` is reloaded
  and checked, and the export's camera inputs are checked before registering. 3.6 GB per model (float32).

## In Studio

| Studio model | Model id | From | Check against LeRobot / `~/grasp` (m100, ±100 = whole range) |
|---|---|---|---|
| `pi05_pathA_early_lora32` | `d9644556` | trained in Studio on Modal (`STUDIO_PI05.md`) | |
| `smolvla_pathA_filtered_step6000` | `1d7cfbeb` | `peter_smolvla_pathA_filtered_step6000` | max 0.19, mean 0.05; both 1.11 from the recorded chunk |
| `smolvla_pathA_filtered_step4000` | `1c7020f3` | `peter_smolvla_pathA_filtered_step4000` | max 1.12, mean 0.04; both 1.18 from the recorded chunk |
| `smolvla_pathA_unfiltered_step6000` | `8e6acbe5` | `peter_smolvla_pathA_unfiltered_step6000` | max 0.20, mean 0.05; 1.10 and 1.12 from the recorded chunk |
| `smolvla_sim_grasp_release_v4_m100` (s4) | `bfb73542` | `peter_smolvla_sim_grasp_release_v4` | max 0.14, mean 0.02; full 640x480 hand picture instead of 256x192: max 0.59 |
| `sk1_grabplus_all_s4init_26k_step_10000_m100` (GRAB+) | `bcedadc6` | `grabplus_latest` | max 1.32, mean 0.25; **full 640x480 hand picture instead of 256x192: mean 2.8, max 17.7** |
| `s4low_v1_s4init_10k_step_10000_m100` (s4-low) | `a4f9c793` | `s4low_latest` | max 0.18, mean 0.06; full picture instead of 256x192: max 1.33 |

The check feeds both the same inputs: for a simulation model LeRobot gets the radians and the 256x192 hand picture,
exactly as `~/grasp` does, and its chunk is converted back to m100. Studio's runtime, however, hands the model the
hand camera at its full 640x480, which the model then scales down itself. For s4 and s4-low that changes the chunk by
at most 0.6 and 1.3; **GRAB+ reacts to it** (up to 17.7 on one joint at the test frame), so from Studio it does not
behave like in `~/grasp`. Compare GRAB+ on the arm through `~/grasp`, or test it in Studio before relying on it.

The three path A models imported first at 10:37-10:41 named their cameras `images.images.camera1/2` (the checkpoint's
own names), which Studio's runtime cannot match to "top" and "hand"; they were replaced by the ones above.

All are tied to the dataset `NoDepth_1705_pathA_filtered`, whose environment ("Depth (Top+SideD+Hand)") has Hand
first, then Top and SideD, and the SO-101 follower; a one-camera simulation model therefore reads Hand.

Caveats for running the simulation models from Studio: `~/grasp` adds a harness Studio does not have. It closes the
gripper fully once the policy's command drops below 22 m100 at most 2 cm above the table (the simulation closes only
to about 15 and then lets its pipeline finish), waits for the jaws to settle before the lift, and starts right above
the brick from the top camera's map. Without it the grasps can be weaker than in `~/grasp`.

## Not in Studio

- **xo** (`xo_latest` = `sk1_xo_realcam_s4init_30k_step_30000`): trained in the simulation (joints in radians) with a
  top camera at 256x256 besides the hand camera. How its top picture is cropped from the real 1280x720 one is not
  known here, and Studio would hand it the whole frame; the converter refuses it (it was imported by mistake at 10:24
  as a path A model and deleted at 10:25 unused).
- Vision models (PatchCore and YOLO11n-cls in `station_inspection_v1`, `station_inspection_v2_masked`, the YOLO-seg
detector): Studio has no place for them; they stay in `~/so101-models` and on Hugging Face.
