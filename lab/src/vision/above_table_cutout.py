"""Image-only side-camera background removal for real recordings without depth (2026-12-05).

Owner's rule after the EMA cutout erased bricks: keep EVERYTHING below the top edge of the table (table, bricks,
plates untouched) and above it keep only what YOLOE segments as robotic arm / plastic brick / plate; the rest is
black, like the sim's segmentation cutout. YOLOE-11s-seg with text classes, table edge and arm mask smoothed over
time (call reset() at every episode start). Measured 23.8 ms/frame on the Intel Arc XPU (laptop), so the same
class can run live in the deploy runner; train and deploy MUST use the same remover.
Known weak spot: a fast-moving arm can be missed for a few frames (motion blur).
"""
from __future__ import annotations

import numpy as np

CLASSES = ["robotic arm", "plastic brick", "plate", "table"]


class AboveTableCutout:
    def __init__(self, weights: str = "yoloe-11s-seg.pt", device: str | None = None, conf: float = 0.08,
                 imgsz: int = 640, table_ema: float = 0.15, mask_ema: float = 0.55):
        import torch
        from ultralytics import YOLOE

        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")
        self.model = YOLOE(weights)
        self.model.set_classes(CLASSES, self.model.get_text_pe(CLASSES))
        self.conf, self.imgsz, self.table_ema, self.mask_ema = conf, imgsz, table_ema, mask_ema
        self.reset()

    def reset(self) -> None:
        self.table_y = None
        self.mask = None

    def alpha(self, rgb: np.ndarray) -> np.ndarray:
        import cv2

        h, w = rgb.shape[:2]
        res = self.model.predict(rgb[..., ::-1], device=self.device, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        fg = np.zeros((h, w), np.float32)
        if res.boxes is not None and len(res.boxes):
            cls = res.boxes.cls.int().cpu().tolist()
            xyxy = res.boxes.xyxy.cpu().numpy()
            ys = [float(xyxy[k, 1]) for k, c in enumerate(cls) if c == 3]
            if ys:
                y = min(ys)
                self.table_y = y if self.table_y is None else self.table_ema * y + (1 - self.table_ema) * self.table_y
            if res.masks is not None:
                masks = res.masks.data.float().cpu().numpy()
                for k, c in enumerate(cls):
                    if c in (0, 1, 2):
                        fg = np.maximum(fg, cv2.resize(masks[k], (w, h), interpolation=cv2.INTER_LINEAR))
        fg = cv2.morphologyEx((fg > 0.35).astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))).astype(np.float32)
        self.mask = fg if self.mask is None else self.mask_ema * fg + (1 - self.mask_ema) * self.mask
        m = (self.mask > 0.30).astype(np.float32)
        y_cut = int(round(self.table_y)) if self.table_y is not None else int(h * 0.68)
        m[max(0, y_cut):, :] = 1.0
        return cv2.GaussianBlur(m, (5, 5), 0)

    def apply(self, rgb: np.ndarray) -> np.ndarray:
        a = self.alpha(rgb)
        return np.clip(rgb.astype(np.float32) * a[..., None], 0, 255).astype(np.uint8)
