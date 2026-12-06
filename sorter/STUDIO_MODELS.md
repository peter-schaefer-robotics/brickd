# Our models in Physical AI Studio

State on 2026-12-06, robot laptop, Studio project "SO 101".

## What Studio takes

Studio imports only its own model format: a folder with `model.ckpt` (the Lightning checkpoint it loads to export
or train further) and `exports/<backend>/manifest.json` (`format: policy_package`, what its runtime runs), through
`physicalai-studio models import-dir` (local folder) or `physicalai-studio hf model import` (Hugging Face). There is
no upload in the UI and no slot for anything but robot policies (ACT, SmolVLA, Pi0.5, MolmoAct2, ...). LeRobot
`pretrained_model` folders, as all our SmolVLAs are, have to be converted first.

`scripts/studio_import_smolvla.py` does that inside Studio's container (CPU only): it loads the checkpoint as Studio's
own SmolVLA (physicalai) in float32 with Studio's camera names on the trained slots (top -> camera1, hand ->
camera2), compares it with LeRobot on a real frame pair of the path A data (same zero start noise), writes
`model.ckpt` and the torch export, reloads the checkpoint, and registers it. `scripts/studio_import_models.sh` runs
it for folders in `~/so101-models`:

```bash
~/studio_import_models.sh peter_smolvla_pathA_filtered_step6000
```

Each model then needs 3.6 GB in Studio (float32 checkpoint and export). OpenVINO can be exported from Studio itself.

## In Studio

| Studio model | From | Check against LeRobot (m100 units, ±100 = whole range) |
|---|---|---|
| `pi05_pathA_early_lora32` | trained in Studio on Modal (`STUDIO_PI05.md`) | |
| `smolvla_pathA_filtered_step6000` | `peter_smolvla_pathA_filtered_step6000` | max difference 0.19; both 1.11 from the recorded chunk |
| `smolvla_pathA_filtered_step4000` | `peter_smolvla_pathA_filtered_step4000` | max difference 1.12; both 1.18 from the recorded chunk |
| `smolvla_pathA_unfiltered_step6000` | `peter_smolvla_pathA_unfiltered_step6000` | max difference 0.20; 1.10 and 1.12 from the recorded chunk |

All are tied to the dataset `NoDepth_1705_pathA_filtered` (or `_early`), whose environment has the hand and top
cameras and the SO-101 follower: that is the environment Studio's runtime loads for them.

## Not in Studio yet

- **Simulation-trained SmolVLAs** (`peter_smolvla_sim_grasp_release_v4` = s4, `grabplus_latest`, `s4low_latest`,
  `xo_latest`): hand camera only (256x192) and joints in the simulator's radians (state mean about 0-1.5, std
  0.2-1.2). Studio would feed them m100 values and move the arm wrongly, so the converter refuses them. The unit
  change (`m100_to_sim` in `smolvla_grasp_test.py`) is affine per joint, so it can be folded exactly into the
  normalisation statistics (mean' = (mean - b) / a, std' = std / a for state and action); with a hand-only camera map
  that would make them run in Studio in its own units. Not done yet.
- **Vision models** (PatchCore and YOLO11n-cls in `station_inspection_v1`, `station_inspection_v2_masked`, the
  YOLO-seg detector): Studio has no place for them; they stay in `~/so101-models` and on Hugging Face.
