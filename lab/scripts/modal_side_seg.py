"""YOLO11n-seg for the held brick in the side (inspection) camera crop (owner 2026-12-06). One class "brick".

Data: scripts/side_seg_prep.py on the robot laptop -> ~/so101-data/side_seg_v1 (images/labels/masks per split),
uploaded to the Modal volume `so101-side-seg` as /data/side_seg_v1:
    modal volume create so101-side-seg
    tar cf side_seg_v1.tar -C side_seg_v1 images labels masks data.yaml meta.csv summary.json
    modal volume put so101-side-seg side_seg_v1.tar /data/side_seg_v1.tar
Train (L4), test IoU vs the label masks, OpenVINO export, everything under /runs/<name>/ on the volume:
    modal run scripts/modal_side_seg.py --name smoke --epochs 1            # smoke first (mistake 10)
    modal run --detach scripts/modal_side_seg.py --name v1 --epochs 100
Get the results:  modal volume get so101-side-seg /runs/v1 ./side-seg-v1
"""
import json
import os
import shutil
import threading
import time
from pathlib import Path

import modal

app = modal.App("so101-side-seg")
vol = modal.Volume.from_name("so101-side-seg", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("libgl1", "libglib2.0-0")
         .uv_pip_install("torch==2.10.0", "torchvision==0.25.0", "ultralytics==8.4.227", "openvino>=2025.4,<2026.6",
                         "opencv-python-headless", "numpy", "pyyaml"))


def _post(m, dil):
    """station_mask's style: the filled convex hull, dilated by a dil x dil square (0 = none)."""
    import cv2
    import numpy as np
    pts = cv2.findNonZero(m.astype(np.uint8))
    if pts is None:
        return m.astype(bool)
    out = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(out, cv2.convexHull(pts), 1)
    if dil > 1:
        out = cv2.dilate(out, np.ones((dil, dil), np.uint8))
    return out > 0


def _pick(r, shape):
    """The held brick among the detections: highest confidence (masks at the crop's size). None if nothing."""
    import cv2
    import numpy as np
    if r.masks is None or len(r.boxes) == 0:
        return None, 0.0
    k = int(np.argmax(r.boxes.conf.cpu().numpy()))
    m = r.masks.data[k].cpu().numpy()
    if m.shape != shape:
        m = cv2.resize(m.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return m > 0.5, float(r.boxes.conf[k])


def _iou_eval(model, ds: Path, split: str, device, conf=0.25, imgsz=320):
    import cv2
    import numpy as np
    rows = []
    for img in sorted((ds / "images" / split).glob("*.png")):
        lab = cv2.imread(str(ds / "masks" / split / img.name), 0) > 0
        bgr = cv2.imread(str(img))
        r = model.predict(bgr, imgsz=imgsz, conf=conf, device=device, verbose=False, retina_masks=True)[0]
        m, c = _pick(r, lab.shape)
        row = {"id": img.stem, "conf": round(c, 3), "found": m is not None}
        for tag, dil in (("raw", None), ("hull", 0), ("hull_d3", 3), ("hull_d7", 7)):
            if m is None:
                row[tag] = 0.0
                continue
            mm = m if dil is None else _post(m, dil)
            row[tag] = round(float((mm & lab).sum() / max(1, (mm | lab).sum())), 4)
        rows.append(row)
    summ = {"n": len(rows), "found": sum(r["found"] for r in rows)}
    for tag in ("raw", "hull", "hull_d3", "hull_d7"):
        v = np.array([r[tag] for r in rows])
        summ[tag] = {"mean": round(float(v.mean()), 4), "median": round(float(np.median(v)), 4),
                     "p10": round(float(np.quantile(v, 0.1)), 4), "lt_0.8": int((v < 0.8).sum())}
    return summ, rows


@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=2 * 3600, cpu=8, memory=16384)
def train(name: str, data: str = "side_seg_v1", epochs: int = 100, batch: int = 32, imgsz: int = 320):
    import csv
    from ultralytics import YOLO
    import tarfile
    ds = Path("/tmp/ds")
    tar = Path("/vol/data") / f"{data}.tar"           # one file: copying ~2700 small files off the volume took >10 min
    t0 = time.time()
    if tar.is_file():
        with tarfile.open(tar) as tf:
            tf.extractall(ds)
    else:
        shutil.copytree(Path("/vol/data") / data, ds)
    print(f"data ready in {time.time() - t0:.0f} s", flush=True)
    (ds / "data.yaml").write_text(f"path: {ds}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                  "names:\n  0: brick\n")
    out = Path("/vol/runs") / name
    out.mkdir(parents=True, exist_ok=True)
    proj = Path("/tmp/runs")
    stop = threading.Event()

    def sync():                                        # results.csv etc. to the volume while training runs
        while not stop.wait(60):
            try:
                if (proj / name).is_dir():
                    shutil.copytree(proj / name, out / "train", dirs_exist_ok=True)
                    vol.commit()
            except Exception as e:                     # never kill training for a sync hiccup
                print("sync:", e, flush=True)
    th = threading.Thread(target=sync, daemon=True)
    th.start()
    t0 = time.time()
    args = dict(data=str(ds / "data.yaml"), imgsz=imgsz, epochs=epochs, batch=batch, patience=30, seed=0,
                project=str(proj), name=name, exist_ok=True, workers=6, cos_lr=True, plots=True,
                hsv_h=0.005, hsv_s=0.3, hsv_v=0.3, fliplr=0.5, flipud=0.0, degrees=10, translate=0.1, scale=0.3,
                mosaic=0.3, close_mosaic=10, mixup=0.0, copy_paste=0.0, erasing=0.0)
    print("train args", json.dumps(args), flush=True)
    YOLO("yolo11n-seg.pt").train(**args)
    train_s = time.time() - t0
    stop.set()
    run = proj / name
    best = run / "weights" / "best.pt"
    model = YOLO(str(best))
    val = model.val(data=str(ds / "data.yaml"), split="test", imgsz=imgsz, batch=16, plots=False, verbose=False)
    test_map = {"box_map50": round(float(val.box.map50), 4), "box_map50_95": round(float(val.box.map), 4),
                "mask_map50": round(float(val.seg.map50), 4), "mask_map50_95": round(float(val.seg.map), 4)}
    iou_pt, rows_pt = _iou_eval(model, ds, "test", 0, imgsz=imgsz)
    iou_val, _ = _iou_eval(model, ds, "val", 0, imgsz=imgsz)
    ov_dir = Path(model.export(format="openvino", imgsz=imgsz, half=False, dynamic=False))
    ov = YOLO(str(ov_dir), task="segment")
    iou_ov, rows_ov = _iou_eval(ov, ds, "test", "cpu", imgsz=imgsz)
    shutil.copytree(run, out / "train", dirs_exist_ok=True)
    shutil.copy(best, out / "best.pt")
    shutil.copytree(ov_dir, out / "best_openvino_model", dirs_exist_ok=True)
    with open(out / "test_iou_per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_pt[0]) + ["ov_hull_d3"])
        w.writeheader()
        for a, b in zip(rows_pt, rows_ov):
            w.writerow({**a, "ov_hull_d3": b["hull_d3"]})
    metrics = {"name": name, "data": data, "epochs": epochs, "imgsz": imgsz, "batch": batch, "train_s": round(train_s),
               "train_args": args, "test_map": test_map, "test_iou_pt": iou_pt, "val_iou_pt": iou_val,
               "test_iou_openvino_cpu": iou_ov}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    vol.commit()
    print("DONE", json.dumps(metrics), flush=True)
    return metrics


@app.local_entrypoint()
def main(name: str = "v1", data: str = "side_seg_v1", epochs: int = 100, batch: int = 32, imgsz: int = 320):
    print(json.dumps(train.remote(name, data, epochs, batch, imgsz), indent=1))
