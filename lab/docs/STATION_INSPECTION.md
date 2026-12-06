# Station inspection models (circle / cross / anomaly)

State 2026-12-06 ~04:00 CET. Models: HF `IntelHack/so101-station-inspection` (private). **Use `v2_masked/`.**

The arm holds a brick in front of the side D415 at the station and turns it: 9 rolls × 2 tilts = 18 views
(`scripts/station_capture.py` on the robot laptop, branch `station-capture-top-video` / `peter-dev`). Each view is
cut with `station_capture.side_crop` (256×256). Two models judge every view:

| model | question | files (HF `v2_masked/`, Intel `~/so101-models/station_inspection_v2_masked/`) |
|---|---|---|
| YOLO11n-cls, classes `good` / `circle` / `cross` | which mark? | `cls/best.pt`, `cls/best_openvino_model/`, `cls/preprocess.json` |
| Anomalib PatchCore (wide_resnet50_2 l2+l3) | anything wrong? | `patchcore/model.xml/.bin`, `patchcore/calibration.json` |

## Use in the chain

```bash
python -m src.chain.server ... \
  --inspect-cls ~/so101-models/station_inspection_v2_masked/cls/best.pt \
  --inspect-patchcore ~/so101-models/station_inspection_v2_masked/patchcore
```

`src/chain/inspect_auto.py` (`AutoInspector`) does the preprocessing by itself:
- **Mask** (`src/perception/station_mask.py`): only the held brick stays (its hue from the crop centre, saturated
  pixels of that hue, filled to the convex hull so marks and dark faces stay; jaw, arm, table, clutter black).
  Applied to PatchCore when `calibration.json` has `"mask": "station"`, to the classifier when `preprocess.json`
  next to `best.pt` (or in the OpenVINO folder) has `{"mask": "station"}`.
- Classifier input: BGR, 224 px (Ultralytics convention; the chain hands RGB, `inspect_auto` converts). A mark counts
  at p ≥ 0.6.
- PatchCore input: 1×3×256×256 RGB in [0, 1], output `pred_score` in [0, 1] (Anomalib normalisation).
  `clean_max` 0.434 = 90th, `defect_min` 0.676 = 99th percentile of clean views; high on purpose because a brick is
  judged by its worst of 18 views and the classifier names the mark.
- ~40–50 ms per view for both + mask on the laptop CPU (Intel PC: same, plus 1 s warm-up).

Both `inspect_auto.py` and `station_mask.py` must be in the robot's checkout (`~/intelhack-main/so101-lab`).

## Data and labels

`~/so101-data/station_capture` on the robot laptop (photos stay there; not on HF or git). Snapshot 2026-12-06 01:30:
31 bricks, 558 crops — good 11 bricks (7 runs), circle 11 (5 runs), cross 9 (2 runs).

`configs/defect_labels/station_capture_2026-12-06.json`: **per-crop labels checked by eye.** A mark shows only in
some of the 18 views; views 0–8 = tilt 0, rolls −140…+140 (35° steps), 9–17 = tilt −15.
- visible marks: 44 circle views (8 bricks), 30 cross views (6 bricks); 4 ambiguous views left out; all other views
  of a defect brick count as clean faces (`good`).
- **6 bricks of defect runs show no mark in any view** (circle 1206_004750/b02, 1206_005759/b02, 1206_005759/b03;
  cross 1206_011114/b03, 1206_011114/b05, 1206_011916/b04) — mix-ups at capture time or marks on hidden faces.
- For new data: add the new bricks to the labels file (the `--review <class>` page of `station_capture.py` shows
  each brick's 18 views), then retrain.

## Training

`scripts/train_defect_models.py` (env `~/.cache/so101-defect-env`: Python 3.12, torch 2.10 **CPU**, anomalib 2.8.0,
ultralytics 8.4.227, openvino 2026.4, onnx + onnxscript):

```bash
python scripts/train_defect_models.py --data ~/so101-data-local/station_capture \
    --out runs/defect_models/<tag> --mask --coreset 0.01 --synth 150     # ~20 min on the laptop CPU
```

Stages (`--skip cls,patchcore,final_cls,final_patchcore`): validation split → final models on all bricks →
OpenVINO export + `calibration.json` / `preprocess.json`.
- **Validation by physical brick:** 6 held-out bricks (`val_bricks` in the labels file).
- **Classifier:** from `yolo11n-cls.pt`, 40 epochs, imgsz 224; hsv_h 0, scale 0.2, erasing 0 (no crop that loses the
  mark). Real defect views **balanced per physical brick** (one brick with its circle on the stud face, seen in all
  18 views, had taught "studs = circle") plus **~145 synthetic marks per class** (`synth_mark`: hand-drawn-looking
  black circles / crosses on clean training views).
- **PatchCore:** memory bank from the good bricks only; normalisation set = clean views of defect bricks + mark views.
  Coreset 0.01 scores like 0.1 and fits in 2 min instead of 10.

Gotchas: torch 2.8's dynamo ONNX exporter fails on PatchCore → torch 2.10 and a static input
(`onnx_kwargs={"dynamic_axes": {}}`); `uv pip install` with a PyPI extra index pulls the 7 GB CUDA torch → install
`torch==2.10.0+cpu` with `--no-deps` from the CPU index. On NixOS the uv Python only runs from the agent shell (not
from a bare systemd unit); wrap runs in `systemd-run --user --scope -p MemoryMax=10G`.

## Results (6 held-out bricks; `eval/` on HF)

| | v1 (no mask) | **v2_masked** |
|---|---|---|
| classifier view accuracy (108 views) | 0.917 | **0.954** |
| recall good / circle / cross | 1.00 / 0.27 / 0.89 | 0.98 / **0.73** / **1.00** |
| bricks right (mark in any view, majority) | 5/6 | **6/6** |
| PatchCore AUROC per brick (worst view) | 0.86 | **0.92** |
| PatchCore AUROC held-out good vs marks (per view) | **0.91** | 0.84 |
| final PatchCore at defect_min: marked / clean bricks flagged | 57 % / 0 % | **79 % / 0 %** |

First classifier (no balancing, no synthetic marks): cross recall 0.00, circle 0.73 only via the studs shortcut.

## Limits and next steps

- Tiny data: 6–8 marked bricks per class, one session and lighting, the same physical bricks reused. Record more
  defect bricks (marks on several faces, small and large) — circle is the weakest class.
- Two clean views of held-out bricks were called "cross" (v2); per brick still right.
- Texture projection (unwrapped faces) exists only for the top camera (`src/perception/brick_tex3d.py`, chain
  `FitsView`, display only). For the station it would need a side-camera calibration (from the recorded joints +
  jaw-tip positions) and the brick's box from FK; masking already removes most of the background it would remove.
