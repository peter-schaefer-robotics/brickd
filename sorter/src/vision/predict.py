"""Run the deployed chain on new photos (e.g. from a phone): every brick is found, cropped and judged.

    python -m src.vision.predict --images datasets/iphone
    python -m src.vision.predict --images datasets/iphone --calibrate datasets/iphone/good

Reads JPG, PNG and HEIC. Writes annotated copies without metadata (no GPS) and predictions.json to --out.
--calibrate sets the PatchCore threshold from photos of good bricks (the highest score among them), which
the sim threshold needs on real images. If --images has class subfolders (good/, circle/, ...), each photo is
taken to show one brick (the most confident one near the centre) and the decisions are scored.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.vision.train import ANOMALY_THRESHOLD, DET_CONF, DET_IMGSZ, Inspector, decide, summarize

SUFFIXES = ('.jpg', '.jpeg', '.png', '.heic', '.heif')
COLORS = {'GOOD': (60, 200, 60), 'RECHECK': (0, 200, 255)}  # BGR; defects red


def load(path):
    """RGB pixels with the EXIF rotation applied; metadata is not carried over."""
    from pillow_heif import register_heif_opener
    register_heif_opener()
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert('RGB'))


def bricks(insp, rgb):
    """All brick boxes (x0, y0, x1, y1) with confidences, most central first."""
    res = insp.detector.predict(rgb[..., ::-1].copy(), conf=DET_CONF, imgsz=DET_IMGSZ, device=insp.det_device, verbose=False)[0]
    boxes, conf = res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()
    h, w = rgb.shape[:2]
    centre = np.hypot((boxes[:, 0] + boxes[:, 2]) / 2 - w / 2, (boxes[:, 1] + boxes[:, 3]) / 2 - h / 2) / max(h, w)
    order = np.argsort(-(conf - centre))
    return boxes[order], conf[order]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--images', required=True)
    p.add_argument('--models', default='runs/vision_v2', help='output folder of src.vision.train or modal_train')
    p.add_argument('--out', default='runs/predict')
    p.add_argument('--device', default='CPU', help='OpenVINO device: CPU, GPU or NPU')
    p.add_argument('--calibrate', help='folder of photos of good bricks for the PatchCore threshold')
    a = p.parse_args()
    insp, out = Inspector(Path(a.models), a.device.upper()), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    threshold = ANOMALY_THRESHOLD
    if a.calibrate:
        scores = []
        for path in sorted(q for q in Path(a.calibrate).rglob('*') if q.suffix.lower() in SUFFIXES):
            rgb = load(path)
            boxes, _ = bricks(insp, rgb)
            if len(boxes):
                scores.append(insp.judge(Inspector.crop(rgb, boxes[0]))[1])
        threshold = max(scores)
        print(f'PatchCore threshold from {len(scores)} good photos: {threshold:.3f} (sim threshold {ANOMALY_THRESHOLD})')
    records, labels, probs, pc_scores = [], [], [], []
    for path in sorted(q for q in Path(a.images).rglob('*') if q.suffix.lower() in SUFFIXES):
        rgb = load(path)
        boxes, conf = bricks(insp, rgb)
        canvas, found = np.ascontiguousarray(rgb[..., ::-1]), []
        thick = max(2, rgb.shape[1] // 400)
        for box, c in zip(boxes, conf):
            pr, score = insp.judge(Inspector.crop(rgb, box))
            cls, cls_conf = insp.names[int(np.argmax(pr))], float(np.max(pr))
            verdict = decide(cls, cls_conf, score > threshold)
            found.append(dict(box=[round(float(v)) for v in box], detector=round(float(c), 3), cls=cls,
                              cls_conf=round(cls_conf, 3), patchcore=round(score, 3), verdict=verdict))
            x0, y0, x1, y1 = map(int, box)
            col = COLORS.get(verdict, (50, 50, 230))
            cv2.rectangle(canvas, (x0, y0), (x1, y1), col, thick)
            cv2.putText(canvas, f'{verdict} {cls} {cls_conf:.2f} PC {score:.2f}', (x0, max(y0 - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, thick / 3, col, thick, cv2.LINE_AA)
        cv2.imwrite(str(out / f'{path.stem}.jpg'), canvas)  # OpenCV writes no EXIF: no GPS, no device data
        records.append(dict(file=path.name, bricks=found))
        print(f'{path.name}: ' + (', '.join(f"{b['verdict']} ({b['cls']} {b['cls_conf']:.2f})" for b in found) or 'no brick found'))
        if path.parent != Path(a.images):  # class subfolder: score the most central brick
            labels.append(path.parent.name)
            probs.append(insp.judge(Inspector.crop(rgb, boxes[0]))[0] if len(boxes) else None)
            pc_scores.append(found[0]['patchcore'] if found else None)
    report = {'threshold': threshold, 'photos': records}
    if labels:
        import src.vision.train as t
        t.ANOMALY_THRESHOLD = threshold  # score the hybrid with the calibrated threshold
        report['summary'] = summarize(labels, probs, pc_scores, insp.names)
        print(json.dumps(report['summary']['approaches'], indent=1))
    (out / 'predictions.json').write_text(json.dumps(report, indent=1))
    print(f'annotated photos and predictions.json in {out}')


if __name__ == '__main__':
    main()
