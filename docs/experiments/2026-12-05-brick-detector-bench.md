# 2D brick detector bench: colour segmentation vs YOLOE / open-vocab vs a YOLO11n fine-tuned on real frames (2026-12-05)

Question: which 2D detector should feed the 3D brick tracking of the digital twin (`so101-twin` on the Intel PC,
`twin/perception/`)? Speed matters: YOLOE-11s ran at ~340 ms/frame on the Intel laptop CPU.

## TL;DR
1. **A YOLO11n-seg fine-tuned on real top-camera frames is the best detector we have**: on the twin's hand-checked test set
   it finds 158/162 bricks with 7 false (brick F1 0.97; colour right 154/158; plates 99/99), at **31 ms/frame** OpenVINO
   CPU (6 threads). The colour segmentation it was trained from: 152/162, 4 false (F1 0.96), 42 ms on 1 thread.
2. **No hand labels were needed:** the twin's colour segmentation auto-labelled 1,547 frames of the 57 non-test build
   episodes; the student ends up finding more bricks than its teacher.
3. **Zero-shot models are worse and slow on CPU.** Best: YOLOE-26l with visual prompts, F1 0.92 at 528 ms. Text prompts
   need colour names ("green toy brick"); "plastic brick" finds 0 bricks. YOLO-World, Grounding DINO, prompt-free YOLOE
   and the team's sim-trained YOLO11n-seg (F1 0.54, many false hits on ArUco codes) are far behind; OWLv2 >25 s/frame.
4. **On the new recordings (1280×720 top camera, central ArUco sheets removed) it still works** without re-training:
   agrees with colour seg on 1,292 bricks, misses only 20 that colour seg finds, and most of its extra detections are
   real bricks colour seg misses (green on the green plate, held, occluded). Needs `agnostic_nms=True` and conf ≈ 0.3.
5. **Possible later step: re-train on the new data** (new brick set, new camera). Not needed for now; see the last section.

## Test set and metric
The twin's `twin/perception/eval2d.py`: 33 real top frames from 11 held-out episodes of `IntelHack/so101-real-build-68`
(0, 5, 12, 20, 27, 34, 43, 50, 55, 62, 67), 162 bricks and 99 plates checked by eye (`eval2d_gt.json`). A detection is
found if a GT point of its class lies in its box; leftovers are false. Each model at its best confidence (brick F1).
Times: CPU, 6 threads, 640×480 input, PyTorch unless marked (the local GPU was busy with a pi0.5 eval).

| Detector | conf | Bricks found | False (on ArUco) | Brick F1 | Plates | ms/frame |
|---|---|---|---|---|---|---|
| **YOLO11n-seg fine-tuned on real frames, OpenVINO** | 0.15 | **158/162** | 7 (0) | **0.97** | 99/99 | **31** |
| same, PyTorch | 0.075 | 158/162 | 7 (0) | 0.97 | 99/99 | 55 |
| colour segmentation (twin) | – | 152/162 | 4 (0) | 0.96 | 98/99 | 42 (1 thread) |
| YOLOE-26l, visual prompts (1 reference frame) | 0.075 | 141 | 5 | 0.92 | 99/99 | 528 |
| YOLOE-26l, colour text prompts | 0.15 | 139 | 7 | 0.90 | 99/99 | 590 |
| YOLOE-11s, colour text prompts, imgsz 960 | 0.075 | 141 | 15 | 0.89 | 98/99 | 927 |
| YOLOE-11l, colour text prompts | 0.05 | 133 | 5 | 0.89 | 99/99 | 681 |
| YOLOE-11l, visual prompts | 0.2 | 132 | 7 | 0.88 | 99/99 | 614 |
| YOLOE-26l, "toy brick" / "plate" | 0.05 | 130 | 7 | 0.87 | 99/99 | 543 |
| YOLOE-26s, visual prompts | 0.075 | 119 | 11 | 0.82 | 99/99 | 249 |
| YOLOE-11s, colour text prompts | 0.05 | 131 | 31 | 0.81 | 97/99 | 143 |
| YOLOE-11s, visual prompts | 0.1 | 129 | 57 | 0.74 | 97/99 | 174 |
| YOLOE-26s, colour text prompts | 0.05 | 132 | 79 | 0.71 | 98/99 | 215 |
| YOLO-World v2 l | 0.02 | 118 | 60 (3) | 0.69 | 98/99 | 602 |
| Grounding DINO tiny | 0.3 | 128 | 93 (3) | 0.67 | 52/99 | 7,432 |
| team's YOLO11n-seg, sim-trained (`vision_v6r`) | 0.6 | 84 | 68 (49) | 0.54 | 99/99 | – |
| YOLO-World v2 s | 0.02 | 116 | 128 (3) | 0.57 | 83/99 | 133 |
| YOLOE-11s prompt-free | 0.05 | 24 | 50 | 0.20 | 10/99 | 1,031 |
| OWLv2 base | – | timed out (>25 s/frame), not scored | | | | |

Earlier run on the Intel laptop CPU (2 threads, niced): YOLOE-11s "plastic brick" 0 bricks (max conf 0.056);
colour prompts at conf 0.1: 102/162, 19 false, 236 ms.

## The fine-tuned model
- **HF:** `IntelHack/so101-brick-seg-real` (private): `best.pt`, `best_openvino_model/`, model card, scripts, full table.
- **Data:** build-68 top camera, 57 episodes (test episodes left out), every 15th frame → 1,547 frames; val = whole
  episodes 1, 10, 19, 29, 38, 47, 57, 66. Labels: polygons from `twin.perception.segment.segment()`.
- **Classes (9):** `brick:{green,red,orange,blue,cyan}`, `plate:{green,pink,blue,yellow}`. The colour is the class.
- **Training:** from `yolo11n-seg.pt`, 20 epochs, imgsz 640, batch 16, CPU (~5.6 min/epoch), `hsv_h=0.005` (cyan and
  blue are a few hue units apart), mosaic, fliplr. Val vs auto-labels: box mAP50 0.982, mask mAP50 0.947.
- **Runtime:** imgsz 640, BGR, **`agnostic_nms=True`, conf ≈ 0.3** (see below). OpenVINO export has a fixed 640 input.

## Test on the new recordings (Intel laptop, 17:40)
`NoDepth_1705` (103 episodes, `~/so101-data/_modal_staging/` on the Intel laptop): top camera now 1280×720, central
ArUco sheets removed, different brick set. 3 frames per episode (start, 1/3, 2/3) = 309 frames. OpenVINO CPU,
4 threads: **39 ms/frame** including the resize. No ground truth, so compared with colour segmentation and checked by eye
(laptop `/tmp/brickseg_test/out/`: `sheet_*.jpg`, `only_yolo.jpg`, `report.txt`; scripts next to it).

| conf | NMS | double boxes on one brick | agree with colour seg | only colour seg | only YOLO | "cyan" hits |
|---|---|---|---|---|---|---|
| 0.15 | per class (default) | 66 | 1,292 | 20 | 345 | 47 |
| 0.15 | agnostic | 0 | 1,292 | 20 | 279 | 25 |
| 0.3 | agnostic | 0 | 1,273 | 39 | 218 | 14 |
| 0.5 | agnostic | 0 | 1,226 | 86 | 136 | 9 |

Eye check of 48 random "only YOLO" bricks (conf 0.15, agnostic): ~33 real bricks that colour seg misses (dark green
on the green plate, in the gripper, partly hidden), ~6 false (all conf < 0.3: gripper over a plate, cables),
~5 red bricks called orange, ~4 boxes on a brick's side face only. Plates right in every sheet. Colour seg itself boxes
the brown cardboard at the left image edge in many frames; the fine-tuned model does not.

Known issues on the new data:
- **Double boxes with two colours on one brick** (e.g. red 0.60 + orange 0.42): fixed by `agnostic_nms=True`.
- **Red ↔ orange** confusion under the new camera/white balance.
- **Inventory changed:** several green bricks (2x4, 2x2s, a small one), two orange, two blue, a red, maybe a yellow,
  no cyan. The class list no longer matches; `brick:cyan` now only produces false hits. "One brick per colour"
  (the twin tracker's identity rule) no longer holds on this data.

## Possible later step: re-train on the new data
Not needed now; the model already transfers. If the brick set stays or accuracy becomes limiting:
1. Auto-label `NoDepth_1540`, `NoDepth_1610`, `NoDepth_1705` top frames with the same `autolabel.py` (colour seg teacher;
   or the current model plus colour seg, to also label the green-on-green bricks colour seg misses).
2. Update the classes to the real brick set (shape + colour, e.g. `green_2x4`, `green_2x2`), drop `cyan`.
3. Train on old + new frames together (~2 h CPU locally, minutes on a GPU), keep `hsv_h` small.
4. Hand-check 20–30 new frames to get a real score on the new layout (no ground truth exists for it yet).

## Where everything is
- Local scratch (bench, may be cleaned): `/tmp/scratch`
  (`bench.py`, `score_all.py`, `autolabel.py`, `train_ft.py`, `RESULTS.md`); copies of the scripts are on HF.
- Intel laptop: `/tmp/brickseg_test/` (new-data test). Nothing in `so101-twin` was changed except adding this finding.
