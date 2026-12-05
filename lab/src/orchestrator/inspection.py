"""Anomaly scoring for "IK investigate": Anomalib (OpenVINO export) scores per face -> a report Gemma can act on.

The report is deliberately small and decision-oriented:

    {"brick": "B3", "routine": "inspect_v1", "verdict": "uncertain", "score": 0.52,
     "thresholds": {"clean": 0.35, "reject": 0.65},
     "faces": {"side_a": {"median": 0.31, "scores": [...]}, "side_b": {"median": 0.52, "scores": [...]}},
     "frames": {"used": 7, "rejected": 2}, "reason": "side_b median 0.52 is between clean 0.35 and reject 0.65",
     "suggestion": "rerun_inspection with version 2 (more angles) or more frames"}

Verdict rules (conservative, like AnomalyFusion/CoverageTracker): any face median >= reject -> defect; every required
face seen in >= min_frames sharp frames and its median <= clean -> clean; everything else -> uncertain.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


class AnomalibScorer:
    """Anomalib model exported to OpenVINO (``engine.export(..., ExportType.OPENVINO)``): crop -> (score, heatmap)."""

    def __init__(self, xml, device="CPU"):
        import openvino as ov

        self.device = device
        self.name = f"anomalib OpenVINO ({device})"
        self.model = ov.Core().compile_model(str(xml), device)
        shape = self.model.input().get_partial_shape()
        self.size = (int(shape[2].get_length()), int(shape[3].get_length())) if shape.rank.get_length() == 4 else (256, 256)
        names = {n for out in self.model.outputs for n in out.get_names()}
        self.score_port = next((self.model.output(n) for n in ("pred_score", "pred_scores") if n in names), self.model.output(0))
        self.map_port = next((self.model.output(n) for n in ("anomaly_map", "anomaly_maps") if n in names), None)
        # Thresholds calibrated for this export (scripts/eval_anomaly_scores.py), if saved next to the model.
        import json
        from pathlib import Path
        cal = Path(xml).with_name("calibration.json")
        self.calibration = json.loads(cal.read_text()) if cal.is_file() else {}

    def score(self, crop: np.ndarray) -> tuple[float, np.ndarray | None]:
        h, w = self.size
        x = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA).transpose(2, 0, 1).astype(np.float32)[None] / 255
        out = self.model([x])
        heat = None if self.map_port is None else np.asarray(out[self.map_port]).squeeze()
        return float(np.asarray(out[self.score_port]).ravel()[0]), heat


def sharp_enough(crop: np.ndarray, min_pixels=150, min_laplacian_var=15.0) -> tuple[bool, str]:
    """The frame-quality gate CoverageTracker uses: enough brick pixels and not blurred."""
    valid = np.any(crop != 0, axis=-1)
    if valid.sum() < min_pixels:
        return False, "brick too small or occluded"
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    if cv2.Laplacian(gray, cv2.CV_32F)[valid].var() < min_laplacian_var:
        return False, "blurred"
    return True, ""


@dataclass
class InspectionLog:
    """Accumulates scored frames for one held brick across inspections and reruns.

    Frames are grouped per *view* (face + routine pose, e.g. "side_a@v2"): a mark is often visible from one pose
    only, so pooling every frame of a face across routines would dilute it. Each view gets a median (robust to
    single-frame noise) and the brick is judged by its worst view.
    """
    brick: str
    clean: float = 0.35
    reject: float = 0.65
    min_frames: int = 3
    required: tuple = ("side_a", "side_b")
    scores: dict = field(default_factory=dict)       # view -> [score, ...]
    rejected: list = field(default_factory=list)     # (view, reason)
    routines: list = field(default_factory=list)
    crops: list = field(default_factory=list)        # (view, crop, score) for the operator view

    def add(self, face: str, crop: np.ndarray, scorer, view: str | None = None) -> float | None:
        view = view or face
        ok, why = sharp_enough(crop)
        if not ok:
            self.rejected.append((view, why))
            return None
        score, _ = scorer.score(crop)
        self.scores.setdefault(view, []).append(round(score, 4))
        self.crops.append((view, crop, score))
        return score

    def report(self, routine: str, model: str = "") -> dict:
        self.routines.append(routine)
        views = {v: {"median": round(float(np.median(s)), 3), "frames": len(s), "scores": s} for v, s in self.scores.items()}
        medians = {v: d["median"] for v, d in views.items() if d["frames"] >= self.min_frames}
        faces = {}
        for v, m in medians.items():
            face = v.split("@")[0]
            faces[face] = max(faces.get(face, 0.0), m)
        score = max(medians.values(), default=None)
        missing = [f for f in self.required if f not in faces]
        worst = max(medians, key=medians.get) if medians else None
        if worst is not None and medians[worst] >= self.reject:
            verdict, reason = "defect", f"view {worst} median {medians[worst]:.2f} >= reject threshold {self.reject}"
        elif missing:
            verdict = "uncertain"
            reason = "not enough sharp frames of " + ", ".join(missing) + f" (need {self.min_frames} per view)"
        elif medians[worst] > self.clean:
            verdict = "uncertain"
            reason = f"view {worst} median {medians[worst]:.2f} is between clean {self.clean} and reject {self.reject}"
        else:
            verdict, reason = "clean", f"every view at or below clean threshold {self.clean} (worst {worst} {medians[worst]:.2f})"
        out = {"brick": self.brick, "routine": routine, "routines_so_far": list(self.routines), "model": model,
               "verdict": verdict, "score": None if score is None else round(score, 3),
               "thresholds": {"clean": self.clean, "reject": self.reject},
               "faces": {f: round(m, 3) for f, m in faces.items()}, "views": views,
               "frames": {"used": sum(len(s) for s in self.scores.values()), "rejected": len(self.rejected)},
               "reason": reason}
        if verdict == "uncertain":
            out["suggestion"] = ("rerun_inspection with version 2 (wider rolls + wrist pitch, more angles)"
                                 if "inspect_v2" not in self.routines else "rerun_inspection with more frames, or treat as defect")
        return out


def contact_sheet(log: InspectionLog, cell=128, cols=6) -> np.ndarray | None:
    """Scored crops in a grid (face + score printed), for the operator UI / debugging."""
    if not log.crops:
        return None
    rows = int(np.ceil(len(log.crops) / cols))
    sheet = np.zeros((rows * cell, cols * cell, 3), np.uint8)
    for i, (view, crop, score) in enumerate(log.crops):
        r, c = divmod(i, cols)
        tile = cv2.resize(crop, (cell, cell), interpolation=cv2.INTER_AREA)
        color = (255, 80, 80) if score >= log.reject else ((80, 255, 120) if score <= log.clean else (255, 210, 60))
        cv2.putText(tile, f"{view} {score:.2f}", (3, cell - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
        sheet[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = tile
    return sheet

