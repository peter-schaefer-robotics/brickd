"""Optional YOLO cut-out of the held brick in the inspection crop (owner 2026-12-06), with station_mask as fallback.

    SO101_INSPECT_CUTOUT=yolo     -> YOLO11n-seg (one class "brick", trained on side-camera crops auto-labelled by
                                     station_mask, scripts/side_seg_prep.py + scripts/modal_side_seg.py), post-processed
                                     like station_mask (filled convex hull; its dilation is learned); station_mask when the
                                     model is missing, fails, or finds nothing.
    unset / station (default)     -> station_mask(bgr, colour) exactly as before.

Model: SO101_SIDE_SEG (default ~/.cache/so101-yoloe/side-seg/best_openvino_model, or a best.pt), OpenVINO on
SO101_SIDE_SEG_DEVICE (auto = NPU when present, else CPU), imgsz 320, conf SO101_SIDE_SEG_CONF (0.25).
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np

from src.perception.station_mask import station_mask

log = logging.getLogger("perception.side_seg")

DEFAULT_MODEL = Path.home() / ".cache/so101-yoloe/side-seg/best_openvino_model"
IMGSZ = 320
DILATE = 0                       # hull fill only: the model learned station_mask's silhouette INCLUDING its 7x7
                                 # dilation; another 7x7 on top cut test IoU 0.93 -> 0.86 (side-seg/metrics.json)
MIN_AREA = 0.03                  # a "brick" smaller than 3 % of the crop is not the held brick -> fallback


def hull_fill(m: np.ndarray, dilate: int = DILATE) -> np.ndarray:
    """station_mask's post-processing: the filled convex hull of the mask, dilated by a dilate x dilate square."""
    pts = cv2.findNonZero(m.astype(np.uint8))
    out = np.zeros(m.shape[:2], np.uint8)
    if pts is None:
        return out > 0
    cv2.fillConvexPoly(out, cv2.convexHull(pts), 1)
    if dilate > 1:
        out = cv2.dilate(out, np.ones((dilate, dilate), np.uint8))
    return out > 0


class SideSegmenter:
    def __init__(self, model: str | Path | None = None, device: str | None = None, conf: float | None = None,
                 imgsz: int = IMGSZ, dilate: int = DILATE):
        path = Path(model or os.environ.get("SO101_SIDE_SEG") or DEFAULT_MODEL).expanduser()
        if not path.exists():
            raise FileNotFoundError(path)
        from ultralytics import YOLO
        device = (device or os.environ.get("SO101_SIDE_SEG_DEVICE") or "auto").lower()
        is_ov = path.is_dir() or path.suffix == ".xml"
        if device == "auto":
            from src.chain.perception import ov_devices
            device = "npu" if is_ov and any(d.startswith("NPU") for d in ov_devices()) else ("ov-cpu" if is_ov else "cpu")
        self.model = YOLO(str(path.parent if path.suffix == ".xml" else path), task="segment")
        # an OpenVINO model on the CPU: device "cpu" (Ultralytics 8.4 warns that "intel:cpu" is deprecated)
        self.device = {"npu": "intel:npu", "gpu": "intel:gpu", "ov-cpu": "cpu"}.get(device, device)
        self.conf = float(conf if conf is not None else os.environ.get("SO101_SIDE_SEG_CONF", 0.25))
        self.imgsz, self.dilate, self.path, self.last_ms = imgsz, dilate, path, None

    def raw(self, bgr: np.ndarray):
        """-> (mask at the crop's size, confidence) of the most confident brick, or (None, 0.0)."""
        t0 = time.perf_counter()
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False,
                               retina_masks=True)[0]
        self.last_ms = round((time.perf_counter() - t0) * 1000, 1)
        if r.masks is None or len(r.boxes) == 0:
            return None, 0.0
        k = int(np.argmax(r.boxes.conf.cpu().numpy()))
        m = r.masks.data[k].cpu().numpy().astype(np.float32)
        if m.shape != bgr.shape[:2]:
            m = cv2.resize(m, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        return m > 0.5, float(r.boxes.conf[k])

    def __call__(self, bgr: np.ndarray) -> np.ndarray | None:
        m, _ = self.raw(bgr)
        if m is None or m.mean() < MIN_AREA:
            return None
        return hull_fill(m, self.dilate)


_SEG: dict = {}


def _segmenter():
    """The process-wide SideSegmenter, or None (model missing / failed to load: logged once, then station_mask)."""
    if "seg" not in _SEG:
        try:
            _SEG["seg"] = SideSegmenter()
            log.info("inspection cut-out: YOLO %s on %s", _SEG["seg"].path, _SEG["seg"].device)
        except Exception as e:
            log.warning("inspection cut-out: YOLO unavailable (%s), using station_mask", e)
            _SEG["seg"] = None
    return _SEG["seg"]


def cutout_mode() -> str:
    return (os.environ.get("SO101_INSPECT_CUTOUT") or "station").strip().lower()


def inspection_mask(bgr: np.ndarray, colour: str | None = None, info: dict | None = None,
                    mode: str | None = None) -> np.ndarray:
    """The held brick's mask for the inspection models. info (optional dict) gets "cutout": which one was used.
    mode: "yolo" / "station", or None = SO101_INSPECT_CUTOUT (a model trained on YOLO cut-outs passes "yolo")."""
    if (mode or cutout_mode()) == "yolo":
        seg = _segmenter()
        if seg is not None:
            try:
                m = seg(bgr)
            except Exception as e:                     # never fail an inspection over the optional cut-out
                log.warning("YOLO cut-out failed (%s), using station_mask", e)
                m = None
            if m is not None:
                if info is not None:
                    info["cutout"] = "yolo"
                return m
        if info is not None:
            info["cutout"] = "station_mask (YOLO fallback)"
        return station_mask(bgr, colour)
    if info is not None:
        info["cutout"] = "station_mask"
    return station_mask(bgr, colour)
