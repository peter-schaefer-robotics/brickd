"""Train and evaluate the brick inspection models on simulated data (src/vision/sim_data.py).

  detect     YOLO11n-seg, one class "brick", trained on overhead and close-up frames. The box is the ROI
             the arm approaches; the mask gives position and yaw (src.perception.detector.YOLODetector).
  classify   YOLO11n-cls on close-up crops: good, circle, cross, mark, tape, stain.
  patchcore  PatchCore (anomalib) fitted on good close-up crops only; it scores anything unusual.
  evaluate   sim test split and, with --real, folders of real images (<folder>/<class>/*.jpg). Real images
             run through the deployed chain: detector box -> square crop -> classifier, PatchCore and
             the hybrid rule. All models run as OpenVINO IR on --device.

    python -m src.vision.train --data datasets/vision_sim --out runs/vision
    python -m src.vision.train --stages evaluate --real /path/to/real/data --device GPU
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

DEFECTS = ('circle', 'cross', 'mark', 'tape', 'stain')
DET_EPOCHS, DET_IMGSZ = 20, 640
CLS_EPOCHS, CLS_IMGSZ = 20, 224
PC_IMAGES, PC_SIZE, PC_CORESET, BACKBONE = 200, 256, 0.02, 'wide_resnet50_2'
YOLO_CONF = 0.8           # below this the classifier is unsure: RECHECK
ANOMALY_THRESHOLD = 0.5   # PatchCore scores are normalized so that the validation threshold is 0.5
DET_CONF, CROP_MARGIN = 0.25, 1.3
SEED = 0


def data_yaml(data, out):
    """YOLO data file pointing at the dataset's current location (it may have moved, e.g. to a cloud volume)."""
    path = out / 'detect_data.yaml'
    path.write_text(f'path: {data / "detect"}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n  0: brick\n  1: bin\n')
    return str(path)


def train_detector(data, out, device, epochs):
    from ultralytics import YOLO
    YOLO(str(out / 'yolo11n-seg.pt')).train(data=data_yaml(data, out), epochs=epochs, imgsz=DET_IMGSZ, batch=16,
                                 device=device, project=str(out), name='detect', exist_ok=True, seed=SEED, flipud=.5)
    YOLO(out / 'detect/weights/best.pt').export(format='openvino', imgsz=DET_IMGSZ)


def train_classifier(data, out, device, epochs):
    from ultralytics import YOLO
    YOLO(str(out / 'yolo11n-cls.pt')).train(data=str(data / 'inspect'), epochs=epochs, imgsz=CLS_IMGSZ, batch=64, device=device,
                                 project=str(out), name='classify', exist_ok=True, seed=SEED,
                                 scale=.2, erasing=0.0, flipud=.5)  # augmentation must not crop or erase the defect
    YOLO(out / 'classify/weights/best.pt').export(format='openvino', imgsz=CLS_IMGSZ)


def train_patchcore(data, out, source=None):
    """PatchCore (Anomalib) on good close-up crops only. source: only crops of one view type, by the collection's
    file names (s = station camera, w = wrist camera): Anomalib learns exactly what its training camera sees, so the
    station's model is fitted on station views of plain bricks alone."""
    from anomalib.data import Folder
    from anomalib.deploy import ExportType
    from anomalib.engine import Engine
    from anomalib.models import Patchcore
    from lightning.pytorch import seed_everything
    root = out / 'patchcore_data'  # bounded subset of good crops: coreset sampling grows with the patch count
    shutil.rmtree(root, ignore_errors=True)
    import re
    keep = (lambda p: re.search(rf'_{source}\d+\.jpg$', p.name) is not None) if source else (lambda p: True)
    goods = sorted(p for p in (data / 'inspect/train/good').glob('*.jpg') if keep(p))
    picked = np.random.default_rng(SEED).choice(len(goods), size=min(PC_IMAGES, len(goods)), replace=False)
    for src, dst in [(goods[i], root / 'train/good') for i in picked] + \
                    [(p, root / 'val' / p.parent.name) for c in ('good', *DEFECTS) for p in (data / 'inspect/val' / c).glob('*.jpg') if keep(p)]:
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst / src.name)
    seed_everything(SEED)
    datamodule = Folder(name='sim_bricks', root=root, normal_dir='train/good', normal_test_dir='val/good',
                        abnormal_dir=[f'val/{c}' for c in DEFECTS if (root / 'val' / c).is_dir()], val_split_mode='same_as_test',
                        train_batch_size=16, eval_batch_size=16, num_workers=0, seed=SEED)
    model = Patchcore(backbone=BACKBONE, coreset_sampling_ratio=PC_CORESET,
                      pre_processor=Patchcore.configure_pre_processor(image_size=(PC_SIZE, PC_SIZE)))
    import torch
    engine = Engine(accelerator='gpu' if torch.cuda.is_available() else 'cpu', default_root_dir=out / 'anomalib')
    engine.fit(model=model, datamodule=datamodule)
    engine.test(model=model, datamodule=datamodule)  # threshold (F1-optimal on val) is baked into the export
    engine.export(model=model, export_type=ExportType.OPENVINO, export_root=out / 'patchcore',
                  input_size=(PC_SIZE, PC_SIZE), onnx_kwargs={'dynamic_axes': {}})


def to_input(rgb, size):
    x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return (x.astype(np.float32) / 255).transpose(2, 0, 1)[None]


class Inspector:
    """Deployed chain on OpenVINO: detector box -> square crop -> classifier + PatchCore -> decision."""

    def __init__(self, out, device):
        import openvino as ov
        import yaml
        from ultralytics import YOLO
        core = ov.Core()
        det_dir, cls_dir = out / 'detect/weights/best_openvino_model', out / 'classify/weights/best_openvino_model'
        self.detector = YOLO(str(det_dir), task='segment')
        self.det_device = 'cpu' if device == 'CPU' else f'intel:{device.lower()}'  # Ultralytics' OpenVINO device names
        self.classifier = core.compile_model(str(cls_dir / 'best.xml'), device)
        names = yaml.safe_load((cls_dir / 'metadata.yaml').read_text())['names']
        self.names = [names[i] for i in sorted(names)]
        self.patchcore = core.compile_model(str(out / 'patchcore/weights/openvino/model.xml'), device)
        self.score_port = self.patchcore.output('pred_score')
        self.mask_port = self.patchcore.output('pred_mask') if any(o.get_any_name() == 'pred_mask' for o in self.patchcore.outputs) else None
        self.ms = {'detect': [], 'classify': [], 'patchcore': []}

    def timed(self, stage, fn, *args):
        t = time.perf_counter()
        result = fn(*args)
        self.ms[stage].append((time.perf_counter() - t) * 1000)
        return result

    def find_brick(self, rgb):
        """Most confident brick box (x0, y0, x1, y1) near the image centre, or None."""
        res = self.timed('detect', lambda: self.detector.predict(rgb[..., ::-1].copy(), conf=DET_CONF, imgsz=DET_IMGSZ,
                                                                device=self.det_device, verbose=False)[0])
        if not len(res.boxes):
            return None, 0
        h, w = rgb.shape[:2]
        boxes, conf = res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()
        centre_dist = np.hypot((boxes[:, 0] + boxes[:, 2]) / 2 - w / 2, (boxes[:, 1] + boxes[:, 3]) / 2 - h / 2) / max(h, w)
        return boxes[np.argmax(conf - centre_dist)], len(boxes)

    @staticmethod
    def crop_box(rgb, box, margin=CROP_MARGIN):
        """(x0, y0, side) of the square crop around a detected box."""
        h, w = rgb.shape[:2]
        side = int(min(max(box[2] - box[0], box[3] - box[1]) * margin, h, w))
        x0 = int(np.clip((box[0] + box[2]) / 2 - side / 2, 0, w - side))
        y0 = int(np.clip((box[1] + box[3]) / 2 - side / 2, 0, h - side))
        return x0, y0, side

    @staticmethod
    def crop(rgb, box, margin=CROP_MARGIN):
        x0, y0, side = Inspector.crop_box(rgb, box, margin)
        return cv2.resize(rgb[y0:y0 + side, x0:x0 + side], (PC_SIZE, PC_SIZE), interpolation=cv2.INTER_AREA)

    def judge(self, crop):
        probs, score, _ = self.judge_full(crop)
        return probs, score

    def judge_full(self, crop):
        """Classifier probabilities, PatchCore score and PatchCore's anomaly mask (PC_SIZE x PC_SIZE, or None)."""
        probs = np.asarray(self.timed('classify', lambda: self.classifier([to_input(crop, CLS_IMGSZ)])[0])).ravel()
        out = self.timed('patchcore', lambda: self.patchcore([to_input(crop, PC_SIZE)]))
        score = float(np.asarray(out[self.score_port]).ravel()[0])
        mask = np.asarray(out[self.mask_port]).reshape(PC_SIZE, PC_SIZE) > 0 if self.mask_port is not None else None
        return probs, score, mask


def decide(cls, conf, anomalous):
    """Hybrid rule; anomalous=None gives the classifier-only variant."""
    if conf <= YOLO_CONF:
        return 'RECHECK'
    if cls != 'good':
        return cls.upper()
    return 'RECHECK' if anomalous else 'GOOD'


def outcome(label, verdict):
    if verdict == 'RECHECK':
        return 'RECHECK'
    if label == 'good':
        return 'correct' if verdict == 'GOOD' else 'good part rejected'
    if verdict == 'GOOD':
        return 'defect passed'
    return 'correct' if verdict == label.upper() else 'correct, no type' if verdict == 'DEFECT' else 'wrong type'


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def auroc(scores, positive):
    scores, positive = np.asarray(scores), np.asarray(positive, bool)
    if positive.all() or not positive.any():
        return None
    ranks = np.argsort(np.argsort(scores)) + 1
    n1, n0 = positive.sum(), (~positive).sum()
    return round(float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), 3)


def summarize(labels, probs, scores, names):
    """Classifier accuracy, PatchCore AUROC and the outcome of the three decision approaches.

    probs/scores are None where the detector found no brick: every approach then answers RECHECK."""
    labels = list(labels)
    seen = [p is not None for p in probs]
    cls = [names[int(np.argmax(p))] if p is not None else None for p in probs]
    conf = [float(np.max(p)) if p is not None else 0.0 for p in probs]
    anomalous = [s is not None and s > ANOMALY_THRESHOLD for s in scores]
    verdicts = {'YOLO only': [decide(c, f, None) for c, f in zip(cls, conf)],
                'PatchCore only': ['RECHECK' if not v else 'DEFECT' if a else 'GOOD' for v, a in zip(seen, anomalous)],
                'Hybrid': [decide(c, f, a) for c, f, a in zip(cls, conf, anomalous)]}
    report = {'images': len(labels), 'per_class': {c: labels.count(c) for c in sorted(set(labels))},
              'classifier_accuracy': round(float(np.mean([c == l for c, l in zip(cls, labels)])), 3),
              'confusion': {l: {c: sum(1 for x, y in zip(labels, cls) if x == l and y == c) for c in names} for l in sorted(set(labels))},
              'patchcore_auroc': auroc([s for s, v in zip(scores, seen) if v], [l != 'good' for l, v in zip(labels, seen) if v]),
              'approaches': {}}
    for name, vs in verdicts.items():
        out = [outcome(l, v) for l, v in zip(labels, vs)]
        wrong = sum(o in ('good part rejected', 'defect passed') for o in out)
        report['approaches'][name] = {**{o: out.count(o) for o in sorted(set(out))},
                                      'wrong_decisions': wrong, 'wrong_rate_ci95': wilson(wrong, len(out))}
    return report


def images_in(folder):
    return [(p.parent.name, p) for p in sorted(Path(folder).glob('*/*')) if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]


def evaluate(data, out, device, real):
    from ultralytics import YOLO
    insp = Inspector(out, device)
    report = {'device': device}
    det = YOLO(str(out / 'detect/weights/best_openvino_model'), task='segment').val(
        data=data_yaml(data, out), split='test', imgsz=DET_IMGSZ, batch=1, device=insp.det_device, plots=False, verbose=False)
    report['sim_detector_test'] = {'box_mAP50': round(float(det.box.map50), 3), 'box_mAP50-95': round(float(det.box.map), 3),
                                   'mask_mAP50': round(float(det.seg.map50), 3), 'mask_mAP50-95': round(float(det.seg.map), 3)}
    sim = images_in(data / 'inspect/test')  # ground-truth crops: the classifier and PatchCore given a correct ROI
    results = [insp.judge(cv2.imread(str(p))[..., ::-1]) for _, p in sim]
    report['sim_test_crops'] = summarize([l for l, _ in sim], [r[0] for r in results], [r[1] for r in results], insp.names)
    for folder in real or []:
        items, chain, given, counts = images_in(folder), ([], []), ([], []), []
        for label, p in items:
            rgb = cv2.imread(str(p))[..., ::-1]
            probs, score = insp.judge(cv2.resize(rgb, (PC_SIZE, PC_SIZE), interpolation=cv2.INTER_AREA))
            given[0].append(probs)  # the image as captured, without the detector
            given[1].append(score)
            box, n = insp.find_brick(rgb)
            counts.append(n)
            probs, score = insp.judge(Inspector.crop(rgb, box)) if box is not None else (None, None)
            chain[0].append(probs)
            chain[1].append(score)
        labels = [label for label, _ in items]
        rep = summarize(labels, *chain, insp.names)
        rep['detector'] = {'brick_found': sum(n > 0 for n in counts), 'images': len(items),
                           'mean_boxes': round(float(np.mean(counts)), 2) if counts else 0}
        report[f'real:{Path(folder).name}'] = rep
        report[f'real:{Path(folder).name}:as_captured'] = summarize(labels, *given, insp.names)
    report['latency_ms_median'] = {k: round(float(np.median(v)), 2) for k, v in insp.ms.items() if v}
    (out / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', default='datasets/vision_sim')
    p.add_argument('--out', default='runs/vision')
    p.add_argument('--pc-source', help="fit PatchCore on one view type only (collection file names: 's' station, 'w' wrist)")
    p.add_argument('--stages', nargs='+', default=['detect', 'classify', 'patchcore', 'evaluate'],
                   choices=['detect', 'classify', 'patchcore', 'evaluate'])
    p.add_argument('--train-device', default='0' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu',
                   help='PyTorch device for YOLO training: 0 (CUDA), mps or cpu')
    p.add_argument('--device', default='CPU', help='OpenVINO device for evaluation: CPU, GPU or NPU')
    p.add_argument('--det-epochs', type=int, default=DET_EPOCHS)
    p.add_argument('--cls-epochs', type=int, default=CLS_EPOCHS)
    p.add_argument('--real', nargs='*', help='folders of real images, <folder>/<class>/*.jpg')
    a = p.parse_args()
    data, out = Path(a.data).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)  # also receives the downloaded base weights
    if 'detect' in a.stages:
        train_detector(data, out, a.train_device, a.det_epochs)
    if 'classify' in a.stages:
        train_classifier(data, out, a.train_device, a.cls_epochs)
    if 'patchcore' in a.stages:
        train_patchcore(data, out, a.pc_source)
    if 'evaluate' in a.stages:
        evaluate(data, out, a.device.upper(), a.real)


if __name__ == '__main__':
    main()
