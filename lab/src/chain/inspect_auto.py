"""Automatic brick inspection for the planner (owner 2026-12-06): PatchCore finds general anomalies, a fine-tuned YOLO
classifier names the mark (circle / cross / clean). Every brick on the table gets this without Gemma asking; Gemma
reads the result next to the brick and decides where it belongs. The scripted "IK investigate" (holding the brick
up to a camera) stays for what this cannot tell: only when the operator asks for it.

    insp = AutoInspector()                      # default models from the IntelHack Hugging Face org
    r = insp.inspect(crop_rgb)                  # {label, mark, mark_p, clean_p, anomaly, pc_verdict, ms}

Models (both swappable on the command line, `--inspect-cls`, `--inspect-patchcore`):
- classifier: any Ultralytics classifier (a `.pt`, or an OpenVINO export folder). Class names come from the model;
  `good`, `clean`, `plain`, `none` count as clean. Default: Peter's YOLO11n-cls `vision_v6r` (classes circle, cross,
  good, mark; trained on renders) from IntelHack/so101-sorter-vision, until the real fine-tune is passed in.
- PatchCore: an Anomalib OpenVINO export (input 1x3x256x256 RGB in [0, 1], output pred_score in [0, 1]) with its
  thresholds (`calibration.json` next to the model: clean <= clean_max, defect >= defect_min). Default: patchcore_v1
  from IntelHack/so101-anomalib-inspection (masked crops, clean <= 0.49, defect >= 0.65).

The crop is the brick seen from above (top camera), masked like PatchCore's training crops (background black).

The label (one view, after src/sorter/anomaly.py on origin/peter-dev: PatchCore decides whether something is wrong,
the classifier names what): circle / cross when the classifier says so with >= MARK_P; "defect" when PatchCore is
sure (>= defect_min) and the classifier names no circle or cross; "clean" when PatchCore is clean and the classifier
agrees; otherwise "uncertain" (Gemma may then ask for an IK investigate or ask the operator).
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("chain.inspect")

CLEAN_NAMES = ("good", "clean", "plain", "none", "normal")
MARK_P = 0.6
CLS_REPO, CLS_FILES = "IntelHack/so101-sorter-vision", "vision_v6r/classify/weights/best_openvino_model"
PC_REPO, PC_FILES = "IntelHack/so101-anomalib-inspection", "patchcore_v1/openvino"


def _hub_folder(repo: str, folder: str) -> Path:
    from huggingface_hub import snapshot_download
    root = snapshot_download(repo, allow_patterns=[folder + "/*"])
    return Path(root) / folder


def brick_mask(rgb: np.ndarray) -> np.ndarray:
    """The brick's pixels in a crop centred on it: saturated colour, the blob nearest the centre."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 1] >= 90) & (hsv[..., 2] >= 50)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.ones(rgb.shape[:2], bool)
    c = np.array(rgb.shape[1::-1]) / 2
    k = 1 + int(np.argmin([np.hypot(*(cent[i] - c)) - 0.002 * stats[i, 4] for i in range(1, n)]))
    blob = (lab == k).astype(np.uint8)
    blob = cv2.dilate(blob, np.ones((5, 5), np.uint8))           # keep the marks on the brick's edge
    return cv2.morphologyEx(blob, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)).astype(bool)


class AutoInspector:
    def __init__(self, cls_path: str | None = None, patchcore_path: str | None = None, device: str = "auto",
                 cls_device: str = "auto"):
        self.cls_path = Path(cls_path) if cls_path else _hub_folder(CLS_REPO, CLS_FILES)
        self.pc_path = Path(patchcore_path) if patchcore_path else _hub_folder(PC_REPO, PC_FILES)
        # patchcore_v1 (the default) was fitted on masked crops; station_capture's crops keep the background
        self.mask = patchcore_path is None
        from src.chain.perception import best_device
        from ultralytics import YOLO
        # the classifier on the NPU when it is an OpenVINO export (a folder *_openvino_model, or one next to the .pt)
        ov_cls = self.cls_path if self.cls_path.is_dir() else self.cls_path.with_name(self.cls_path.stem + "_openvino_model")
        if cls_device == "auto":
            cls_device = best_device("classifier") if ov_cls.is_dir() else "cpu"
        if cls_device.upper() in ("NPU", "GPU") and ov_cls.is_dir():
            self.cls, self.cls_device = YOLO(str(ov_cls), task="classify"), f"intel:{cls_device.lower()}"
        else:
            self.cls, self.cls_device = YOLO(str(self.cls_path), task="classify"), "cpu"
        self.names = None
        import openvino as ov
        xml = self.pc_path if self.pc_path.suffix == ".xml" else self.pc_path / "model.xml"
        if device == "auto":
            device = best_device("patchcore")
        model = ov.Core().read_model(str(xml))
        if any(p.get_partial_shape().is_dynamic for p in model.inputs):   # the NPU (and speed) want a static batch 1
            model.reshape({p.get_any_name(): [1, 3, 256, 256] for p in model.inputs})
        self.pc, self.pc_device = ov.Core().compile_model(model, device), device
        cal = xml.parent / "calibration.json"
        c = json.loads(cal.read_text()) if cal.is_file() else {}
        # station models trained on masked crops (scripts/train_defect_models.py --mask station|yolo):
        # calibration.json "mask" for PatchCore, preprocess.json {"mask": ...} next to the classifier's best.pt.
        # "station": station_mask (or the YOLO cut-out when SO101_INSPECT_CUTOUT=yolo); "yolo" (v3_yolo): the
        # side-view YOLO-seg cut-out always (station_mask only as its fallback)
        cls_pre = (self.cls_path if self.cls_path.is_dir() else self.cls_path.parent) / "preprocess.json"
        cls_pre = cls_pre if cls_pre.is_file() else self.cls_path.parent / "preprocess.json"
        pc_kind = c.get("mask")
        cls_kind = json.loads(cls_pre.read_text()).get("mask") if cls_pre.is_file() else None
        self.pc_station_mask = pc_kind in ("station", "yolo")
        self.cls_station_mask = cls_kind in ("station", "yolo")
        self.cutout = "yolo" if "yolo" in (pc_kind, cls_kind) else None    # None: SO101_INSPECT_CUTOUT decides
        self.clean_max = float(c.get("clean_max", c.get("clean", 0.49)))
        self.defect_min = float(c.get("defect_min", c.get("defect", 0.65)))
        self.label = (f"PatchCore {xml.parent.parent.name}/{xml.parent.name} ({self.pc_device}) + classifier "
                      f"{self.cls_path.name} ({self.cls_device})")
        log.info("auto inspection: %s (clean <= %.2f, defect >= %.2f, cut-out %s)", self.label, self.clean_max,
                 self.defect_min, self.cutout or (pc_kind or cls_kind or "none") + " (SO101_INSPECT_CUTOUT may switch)")

    def patchcore(self, rgb256: np.ndarray) -> float:
        from src.chain import chipstat
        x = (rgb256.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        with chipstat.timed("anomaly model (PatchCore)", chipstat.dev_label(self.pc_device)):
            out = self.pc([x])
        key = next((o for o in self.pc.outputs if "score" in o.get_any_name()), self.pc.outputs[0])
        return float(np.asarray(out[key]).ravel()[0])

    def inspect(self, crop_rgb: np.ndarray, colour: str | None = None) -> dict:
        t0 = time.perf_counter()
        masked = crop_rgb.copy()
        st = None
        if self.pc_station_mask or self.cls_station_mask:
            # "mask": "yolo" models or SO101_INSPECT_CUTOUT=yolo -> the side-view YOLO-seg cut-out (fallback
            # station_mask); otherwise station_mask
            from src.perception.side_seg import inspection_mask
            cut = {}
            st = inspection_mask(cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR), colour, cut, self.cutout)
            self.last_cutout = cut.get("cutout")
        if self.pc_station_mask:
            masked[~st] = 0
        elif self.mask:
            masked[~brick_mask(crop_rgb)] = 0
        anomaly = self.patchcore(cv2.resize(masked, (256, 256), interpolation=cv2.INTER_AREA))
        # Ultralytics reads numpy arrays as BGR (as cv2.imread gives, and as the classifier was trained from files)
        bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
        if self.cls_station_mask:
            bgr[~st] = 0
        from src.chain import chipstat
        with chipstat.timed("mark classifier (YOLO11n-cls)", chipstat.dev_label(self.cls_device)):
            res = self.cls.predict(cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA), verbose=False,
                                   device=self.cls_device)[0]
        names = res.names
        probs = np.asarray(res.probs.data.cpu().numpy() if hasattr(res.probs.data, "cpu") else res.probs.data, float)
        clean_p = float(sum(p for i, p in enumerate(probs) if names[i].lower() in CLEAN_NAMES))
        marks = [(names[i].lower(), float(p)) for i, p in enumerate(probs) if names[i].lower() not in CLEAN_NAMES]
        mark, mark_p = max(marks, key=lambda m: m[1]) if marks else ("clean", 0.0)
        pc = "defect" if anomaly >= self.defect_min else "clean" if anomaly <= self.clean_max else "uncertain"
        if mark in ("circle", "cross") and mark_p >= MARK_P:
            label = mark
        elif pc == "defect":
            label = "defect"
        elif pc == "clean" and clean_p >= 0.5:
            label = "clean"
        else:
            label = "uncertain"
        self.last_mask = st
        return {"label": label, "mark": mark if mark_p >= clean_p else "clean", "mark_p": round(mark_p, 3),
                "clean_p": round(clean_p, 3), "anomaly": round(anomaly, 3), "pc_verdict": pc,
                "ms": round(1000 * (time.perf_counter() - t0))}

    def classify_face(self, face_rgb: np.ndarray) -> dict:
        """The mark classifier alone on one face texture from the overhead camera (rectified, brick colour only): the
        face centred on black like the masked training crops. -> {mark, mark_p, clean_p}."""
        h, w = face_rgb.shape[:2]
        side = int(max(h, w) / 0.7)
        canvas = np.zeros((side, side, 3), np.uint8)
        y0, x0 = (side - h) // 2, (side - w) // 2
        canvas[y0:y0 + h, x0:x0 + w] = face_rgb
        bgr = cv2.cvtColor(cv2.resize(canvas, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
        from src.chain import chipstat
        with chipstat.timed("mark classifier (YOLO11n-cls)", chipstat.dev_label(self.cls_device)):
            res = self.cls.predict(bgr, verbose=False, device=self.cls_device)[0]
        probs = np.asarray(res.probs.data.cpu().numpy() if hasattr(res.probs.data, "cpu") else res.probs.data, float)
        clean_p = float(sum(p for i, p in enumerate(probs) if res.names[i].lower() in CLEAN_NAMES))
        marks = [(res.names[i].lower(), float(p)) for i, p in enumerate(probs) if res.names[i].lower() not in CLEAN_NAMES]
        mark, mark_p = max(marks, key=lambda m: m[1]) if marks else ("clean", 0.0)
        return {"mark": mark, "mark_p": round(mark_p, 3), "clean_p": round(clean_p, 3)}

    @staticmethod
    def summary(r: dict | None) -> str:
        if not r:
            return ""
        what = {"circle": "circle mark", "cross": "cross mark", "defect": "other defect (anomaly)",
                "clean": "clean", "uncertain": "uncertain"}.get(r["label"], r["label"])
        return f"auto-inspection: {what} (classifier {r['mark']} {max(r['mark_p'], r['clean_p']):.2f}, PatchCore {r['anomaly']:.2f})"


# owner 13:35 "we put a lot into the invalid box": PatchCore over its defect_min (0.676) on real views was far too
# common (hand camera 0.73-1.0, side views up to 0.83 on bricks without marks). It counts only when it is clear.
PC_DECIDE = 0.90


def report(inspector: AutoInspector, brick_id: str, views: list, routine: str = "inspect_v1", decide: str = "combined") -> dict:
    """The IK investigate report from crops per view [(view name, [crop, ...]), ...], as the orchestrator hands it to
    Gemma: verdict clean / defect / uncertain (PatchCore, median of a view's frames, the worst view decides, as
    patchcore_v1's card prescribes) and the label the classifier names (circle / cross / clean, or "defect" for an
    anomaly that is neither), with every view's numbers."""
    faces, worst, marks = {}, None, {}
    for name, crops in views:
        rs = [inspector.inspect(c) for c in crops if c is not None and c.size]
        if not rs:
            faces[name] = {"seen": False}
            continue
        a = float(np.median([r["anomaly"] for r in rs]))
        for r in rs:
            if r["label"] in ("circle", "cross"):
                marks.setdefault(r["label"], []).append(r["mark_p"])
        clean_p = float(np.mean([r["clean_p"] for r in rs]))
        faces[name] = {"seen": True, "anomaly": round(a, 3), "clean_p": round(clean_p, 3),
                       "labels": [r["label"] for r in rs]}
        if worst is None or a > worst[1]:
            worst = (name, a)
    if worst is None:
        return {"brick": brick_id, "routine": routine, "verdict": "uncertain", "label": "uncertain", "score": None,
                "faces": faces, "reason": "the brick was not found in any inspection frame"}
    score = worst[1]
    pc = "defect" if score >= inspector.defect_min else "clean" if score <= inspector.clean_max else "uncertain"
    if decide == "yolo":                                  # the 3-class demo: the classifier alone decides
        mark = max(marks, key=lambda m: (len(marks[m]), max(marks[m])), default=None)
        # owner 13:00 ("if we have a clear view showing a defect with a high chance we should respect it"; B14 went to
        # green although its hand view showed a black mark: classifier clean 0.92, PatchCore 0.70/0.73): a confirmed
        # mark names the brick; otherwise a view whose PatchCore median is over defect_min makes it "defect" (blue)
        if mark and (len(marks[mark]) >= 2 or max(marks[mark]) >= 0.9):
            label, by = mark, "classifier"
        elif score >= PC_DECIDE:
            label, by = "defect", "patchcore"
        else:
            label, by = "clean", "classifier + patchcore"
        why = (f"classifier saw a {mark} in {len(marks[mark])} frame(s)" if by == "classifier" else
               f"PatchCore {score:.2f} at {worst[0]} (clear: >= {PC_DECIDE:.2f}): another defect" if by == "patchcore"
               else f"no confirmed circle or cross; PatchCore worst {score:.2f} at {worst[0]} (counts from {PC_DECIDE:.2f})")
        return {"brick": brick_id, "routine": routine, "verdict": "clean" if label == "clean" else "defect",
                "label": label, "score": round(score, 3), "decide": "yolo+pc (confirmed mark, else PatchCore over defect_min)",
                "thresholds": {"clean_max": inspector.clean_max, "defect_min": inspector.defect_min},
                "faces": faces, "decided_by": by, "reason": why}
    # a mark seen in at least two frames (or one very sure) names the brick; otherwise PatchCore's verdict
    mark = max(marks, key=lambda m: (len(marks[m]), max(marks[m])), default=None)
    if mark and (len(marks[mark]) >= 2 or max(marks[mark]) >= 0.9):
        label, verdict = mark, "defect"
    elif pc == "defect":
        label, verdict = "defect", "defect"
    elif pc == "clean" and all(f.get("clean_p", 1) >= 0.5 for f in faces.values() if f.get("seen")):
        label, verdict = "clean", "clean"
    else:
        label, verdict = "uncertain", "uncertain"
    return {"brick": brick_id, "routine": routine, "verdict": verdict, "label": label, "score": round(score, 3),
            "thresholds": {"clean_max": inspector.clean_max, "defect_min": inspector.defect_min},
            "faces": faces, "decided_by": "classifier" if label in ("circle", "cross") else "patchcore",
            "reason": f"worst view {worst[0]}: PatchCore {score:.2f} ({pc})"
                      + (f"; classifier saw a {mark} in {len(marks[mark])} frame(s)" if mark else "")}
