#!/usr/bin/env python3
"""Train the station-inspection models from station_capture's crops (owner 2026-12-06 01:30: "start training the
models and making them ready for deployment (Yolo for kind of defect, anomalib for defect)").

    python scripts/train_defect_models.py --data ~/so101-data-local/station_capture --out runs/defect_models/<tag>

Data: crops/<label>/<stem>.jpg (256x256, side_crop of the side D415) from scripts/station_capture.py, labelled per crop
by configs/defect_labels/station_capture_2026-12-06.json (mark visible / ambiguous / clean face; bricks of a defect
run show their mark only in some of the 18 views).

1. classifier (Ultralytics YOLO11n-cls, classes good / circle / cross): good = every view of the good bricks + the
   clean-faced views of the defect bricks; circle / cross = the views with the mark visible; ambiguous views left out.
   Validation by physical brick (val_bricks in the labels file), then a final model on all bricks -> OpenVINO.
2. anomaly model (Anomalib PatchCore, wide_resnet50_2 layer2+3, 256x256): memory bank from the good bricks only.
   Tested on everything it never saw: held-out good bricks and the clean views of defect bricks (normal) against
   every view with a mark (anomalous). Final model on all good bricks, exported to OpenVINO with Anomalib's
   normalisation (pred_score in [0, 1]) and calibration.json (clean_max, defect_min) for src/chain/inspect_auto.py.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

warnings.filterwarnings("ignore")
os.environ.setdefault("TQDM_DISABLE", "1")
HERE = Path(__file__).resolve().parent
LABELS = HERE.parent / "configs/defect_labels/station_capture_2026-12-06.json"
STEM = re.compile(r"(\d{4}_\d{6})_b(\d+)-(\w+?)_t([+-]\d+)_r([+-]\d+)")
CLASSES = ("good", "circle", "cross")
SIZE, SEED = 256, 0


def view_index(tilt: int, roll: int) -> int:
    return (0 if tilt == 0 else 9) + int(round((roll + 140) / 35))


def mask_items(items, cache: Path, kind: str = "station") -> dict:
    """--mask: every crop reduced to the held brick, background black, as the chain does for a model whose
    calibration.json says "mask": <kind>. station: src.perception.station_mask (its hue from the centre, filled to the
    convex hull, so marks and dark faces stay; jaw, arm, table and other bricks black). yolo: the side-view YOLO11n-seg
    cut-out exactly as at runtime (src.perception.side_seg.inspection_mask with SO101_INSPECT_CUTOUT=yolo: filled hull,
    station_mask when it finds nothing). Written as PNG (cached: crops already in `cache` are reused, so the masking
    can run where the seg model is and the training elsewhere); items point at the masked copies."""
    used = {}
    for it in items:
        dst = cache / it["run_label"] / (it["path"].stem + ".png")
        if not dst.exists():
            sys.path.insert(0, str(HERE.parent))
            from src.perception.side_seg import inspection_mask
            os.environ["SO101_INSPECT_CUTOUT"] = kind
            dst.parent.mkdir(parents=True, exist_ok=True)
            bgr = cv2.imread(str(it["path"]))
            info = {}
            m = inspection_mask(bgr, None, info)
            used[info.get("cutout")] = used.get(info.get("cutout"), 0) + 1
            bgr[~m] = 0
            cv2.imwrite(str(dst), bgr)
        else:
            used["cached"] = used.get("cached", 0) + 1
        it["path"] = dst
    return used


def load_items(data: Path, labels: dict) -> list[dict]:
    """One entry per crop: path, brick id (label/run/bb), view, class for the classifier (None = left out), whether
    the mark is visible, split (val / train)."""
    val = set(labels["val_bricks"])
    items = []
    for lab in CLASSES:
        for p in sorted((data / "crops" / lab).glob("*.jpg")):
            m = STEM.match(p.stem)
            if not m:
                continue
            brick = f"{lab}/{m[1]}/{m[2]}"
            v = view_index(int(m[4]), int(m[5]))
            mark = False
            cls = "good"
            if lab != "good":
                spec = labels["bricks"].get(brick)
                if spec is None:
                    print(f"  (no labels for {brick}: left out)")
                    continue
                if v in spec.get("visible", []):
                    cls, mark = lab, True
                elif v in spec.get("ambiguous", []):
                    cls = None
            items.append(dict(path=p, brick=brick, run_label=lab, view=v, cls=cls, mark=mark,
                              split="val" if brick in val else "train", colour=m[3]))
    return items


# --------------------------------------------------------------------------------------------------------------------
# classifier
# --------------------------------------------------------------------------------------------------------------------
def build_cls_dir(items, root: Path, train_splits: tuple[str, ...], synth: int = 0):
    """root/train/<class>/, root/val/<class>/. Real defect views balanced per physical brick (each brick of a class
    about the same weight: one brick with the circle on its stud face, seen in all 18 views, taught "studs = circle"
    in the first run), the class to ~1/3 of good; plus `synth` synthetic marks per defect class drawn on the train
    good bricks (synth_mark). Validation: real views only."""
    if root.exists():
        shutil.rmtree(root)
    tr = [it for it in items if it["cls"] and it["split"] in train_splits]
    va = [it for it in items if it["cls"] and it["split"] == "val" and not it.get("tag")]   # --mix-masked: not in val
    n_good = sum(it["cls"] == "good" for it in tr)
    rng = np.random.default_rng(SEED)
    donors = [it["path"] for it in tr if it["run_label"] == "good"]
    counts = {}
    for c in CLASSES:
        (root / "train" / c).mkdir(parents=True)
        (root / "val" / c).mkdir(parents=True)
        mine = [it for it in tr if it["cls"] == c]
        n_written = 0
        if c == "good":
            for it in mine:
                os.symlink(it["path"].resolve(), root / "train" / c / (it.get("tag", "") + it["path"].name))
            n_written = len(mine)
        elif mine:
            by_brick = {}
            for it in mine:
                by_brick.setdefault(it["brick"], []).append(it)
            share = n_good / 3 / len(by_brick)
            for b, its in by_brick.items():
                rep = max(1, round(share / len(its)))
                for it in its:
                    for k in range(rep):
                        os.symlink(it["path"].resolve(), root / "train" / c / f"{it.get('tag', '')}{it['path'].stem}__{k}.jpg")
                        n_written += 1
        n_synth = 0
        if c != "good" and synth and donors:
            for k in range(synth):
                src = donors[int(rng.integers(len(donors)))]
                img = synth_mark(cv2.imread(str(src)), c, rng)
                if img is not None:
                    cv2.imwrite(str(root / "train" / c / f"synth_{k:04d}_{src.stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    n_synth += 1
        for it in va:
            if it["cls"] == c:
                os.symlink(it["path"].resolve(), root / "val" / c / it["path"].name)
        counts[c] = dict(real_views=len(mine), real_bricks=len({it["brick"] for it in mine}), train_files=n_written,
                         synthetic=n_synth, val=sum(it["cls"] == c for it in va))
    return counts


def brick_region(bgr: np.ndarray) -> np.ndarray:
    """Where a mark can go: the saturated brick blob nearest the crop's centre, eroded away from its edges."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] >= 90) & (hsv[..., 2] >= 50)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.zeros(bgr.shape[:2], bool)
    c = np.array(bgr.shape[1::-1]) / 2
    k = 1 + int(np.argmax([stats[i, 4] / (1 + np.hypot(*(cent[i] - c)) / 40) for i in range(1, n)]))
    return cv2.erode((lab == k).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0


def synth_mark(bgr: np.ndarray, kind: str, rng) -> np.ndarray | None:
    """A hand-drawn-looking marker circle or cross (black felt pen as on the real bricks: 3-6 px strokes, 18-48 px,
    a little wobble, sometimes not closed / one stroke longer, slight blur) on a clean view of a brick face."""
    region = brick_region(bgr)
    ys, xs = np.nonzero(region)
    if len(xs) < 50:
        return None
    i = int(rng.integers(len(xs)))
    cx, cy = float(xs[i]), float(ys[i])
    size = float(rng.uniform(18, 48))
    th = int(rng.integers(3, 7))
    ang = float(rng.uniform(0, np.pi))
    layer = np.zeros(bgr.shape[:2], np.uint8)
    if kind == "circle":
        a, b = size / 2, size / 2 * float(rng.uniform(0.55, 1.0))  # an ellipse: faces seen at an angle
        t = np.linspace(0, 2 * np.pi * float(rng.uniform(0.85, 1.08)), 60) + float(rng.uniform(0, 2 * np.pi))
        r = 1 + 0.08 * np.sin(t * rng.integers(2, 4) + rng.uniform(0, 6))  # wobble
        pts = np.stack([a * r * np.cos(t), b * r * np.sin(t)], 1)
    else:
        sep = float(rng.uniform(np.radians(55), np.radians(125)))
        l1, l2 = size / 2 * float(rng.uniform(0.8, 1.2)), size / 2 * float(rng.uniform(0.7, 1.3))
        o1, o2 = rng.uniform(-0.25, 0.25, 2) * size / 2  # strokes not crossing at their middles
        s1 = np.array([[-l1 + o1, 0], [l1 + o1, 0]])
        s2 = np.array([[-l2 + o2, 0], [l2 + o2, 0]]) @ np.array([[np.cos(sep), np.sin(sep)], [-np.sin(sep), np.cos(sep)]])
        pts = None
    R = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
    if pts is not None:
        cv2.polylines(layer, [(pts @ R + (cx, cy)).astype(np.int32)], False, 255, th, cv2.LINE_AA)
    else:
        for s in (s1, s2):
            cv2.polylines(layer, [(s @ R + (cx, cy)).astype(np.int32)], False, 255, th, cv2.LINE_AA)
    layer = cv2.GaussianBlur(layer, (3, 3), float(rng.uniform(0.3, 1.0)))
    alpha = (layer.astype(np.float32) / 255 * float(rng.uniform(0.75, 0.95)))[..., None]
    ink = np.array([rng.uniform(10, 45)] * 3, np.float32)
    return (bgr.astype(np.float32) * (1 - alpha) + ink * alpha).clip(0, 255).astype(np.uint8)


def train_cls(root: Path, out: Path, name: str, a) -> Path:
    from ultralytics import YOLO
    model = YOLO(a.cls_base)
    model.train(data=str(root), epochs=a.cls_epochs, imgsz=224, batch=32, device=a.device, workers=a.workers, seed=SEED,
                project=str(out), name=name, exist_ok=True, patience=0, plots=False, verbose=False,
                hsv_h=0.0, scale=0.2, erasing=0.0, fliplr=0.5, degrees=0.0)
    return out / name / "weights" / "best.pt"


def eval_cls(weights: Path, items, mark_p: float = 0.6) -> dict:
    """Per view and per brick on the val bricks, the way src/chain/inspect_auto.py reads the classifier (BGR array in,
    circle / cross when p >= mark_p)."""
    from ultralytics import YOLO
    model = YOLO(str(weights), task="classify")
    names = model.names
    va = [it for it in items if it["split"] == "val"]
    rows = []
    for it in va:
        bgr = cv2.resize(cv2.imread(str(it["path"])), (224, 224), interpolation=cv2.INTER_AREA)
        r = model.predict(bgr, verbose=False)[0]
        p = {names[i]: float(v) for i, v in enumerate(r.probs.data.cpu().numpy())}
        top = max(p, key=p.get)
        said = top if top in ("circle", "cross") and p[top] >= mark_p else "good" if top == "good" else "unsure"
        rows.append(dict(stem=it["path"].stem, brick=it["brick"], view=it["view"], truth=it["cls"], said=said,
                         p={k: round(v, 3) for k, v in p.items()}))
    lab = [r for r in rows if r["truth"]]
    conf = {t: {s: sum(r["truth"] == t and r["said"] == s for r in lab) for s in (*CLASSES, "unsure")} for t in CLASSES}
    per_class = {t: round(conf[t][t] / max(1, sum(conf[t].values())), 3) for t in CLASSES}
    bricks = {}
    for r in rows:
        b = bricks.setdefault(r["brick"], {"truth": r["brick"].split("/")[0], "marks": []})
        if r["said"] in ("circle", "cross"):
            b["marks"].append(r["said"])
    for b in bricks.values():
        b["said"] = max(set(b["marks"]), key=b["marks"].count) if b["marks"] else "good"
        b["ok"] = b["said"] == b["truth"]
    return dict(views=len(lab), accuracy=round(sum(r["truth"] == r["said"] for r in lab) / max(1, len(lab)), 3),
                per_class_recall=per_class, confusion=conf, bricks=bricks, rows=rows)


# --------------------------------------------------------------------------------------------------------------------
# PatchCore
# --------------------------------------------------------------------------------------------------------------------
def fit_patchcore(train, val_good, val_bad, a):
    from anomalib.data import Folder
    from anomalib.engine import Engine
    from anomalib.models import Patchcore
    from lightning.pytorch import seed_everything
    work = Path(tempfile.mkdtemp(prefix="patchcore_", dir=a.tmp))
    for files, d in ((train, "train/good"), (val_good, "val/good"), (val_bad, "val/bad")):
        (work / d).mkdir(parents=True)
        for f in files:
            os.symlink(Path(f).resolve(), work / d / Path(f).name)
    seed_everything(SEED, verbose=False)
    dm = Folder(name="so101_station", root=work, normal_dir="train/good", normal_test_dir="val/good",
                abnormal_dir="val/bad", val_split_mode="same_as_test", train_batch_size=16, eval_batch_size=16,
                num_workers=a.workers, seed=SEED)
    model = Patchcore(backbone="wide_resnet50_2", layers=("layer2", "layer3"), coreset_sampling_ratio=a.coreset,
                      pre_processor=Patchcore.configure_pre_processor(image_size=(SIZE, SIZE)), visualizer=False)
    engine = Engine(accelerator="gpu" if a.device not in ("cpu", "") else "cpu", devices=1, default_root_dir=work / "anomalib", logger=False,
                    enable_progress_bar=False, enable_model_summary=False)
    engine.fit(model=model, datamodule=dm)
    return model, engine, work


def export_patchcore(model, engine, dest: Path) -> Path:
    from anomalib.deploy import ExportType
    model.to("cpu")
    # static 1x3x256x256: torch 2.8's dynamo ONNX exporter cannot translate PatchCore's symbolic batch size
    engine.export(model=model, export_type=ExportType.OPENVINO, export_root=dest, input_size=(SIZE, SIZE),
                  onnx_kwargs={"dynamic_axes": {}})
    xml = next(dest.rglob("model.xml"))
    return xml


def ov_scores(xml: Path, files) -> np.ndarray:
    """pred_score of the exported model exactly as src/chain/inspect_auto.py feeds it (RGB / 255, 1x3x256x256)."""
    import openvino as ov
    net = ov.Core().compile_model(str(xml), "CPU")
    key = next((o for o in net.outputs if "score" in o.get_any_name()), net.outputs[0])
    out = []
    for f in files:
        rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(f)), (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        out.append(float(np.asarray(net([x])[key]).ravel()[0]))
    return np.array(out)


def auroc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return round(float(roc_auc_score(y, s)), 4) if 0 < sum(y) < len(y) else float("nan")


def calibrate_q99(s_norm: np.ndarray, items_norm, items_bad, s_bad: np.ndarray) -> dict:
    """v2_masked's deployed rule (calibration.json note): clean_max = 90th, defect_min = 99th percentile of the normal
    views (the clean views of the defect bricks); the chain takes the worst view of a brick, so defect_min is high on
    purpose and the classifier names circle/cross. Also: share of bricks whose worst view reaches defect_min."""
    clean_max, defect_min = float(np.quantile(s_norm, 0.90)), float(np.quantile(s_norm, 0.99))
    worst = {}
    for it, sc in list(zip(items_norm, s_norm)) + list(zip(items_bad, s_bad)):
        b = worst.setdefault(it["brick"], [0.0, False])
        b[0], b[1] = max(b[0], float(sc)), b[1] or bool(it["mark"])
    marked = [v for v, m in worst.values() if m]
    clean = [v for v, m in worst.values() if not m]
    return dict(clean_max=round(clean_max, 4), defect_min=round(defect_min, 4),
                bricks_worst_view=dict(marked=len(marked), marked_flagged=round(float(np.mean([v >= defect_min for v in marked])), 3) if marked else None,
                                       unmarked=len(clean), unmarked_flagged=round(float(np.mean([v >= defect_min for v in clean])), 3) if clean else None))


def calibrate(s_norm: np.ndarray, s_bad: np.ndarray) -> dict:
    """clean_max: 90 % of the normal views at or under it; defect_min: the threshold with the best balanced accuracy
    (never under clean_max). One view decides little: inspect_auto/report take the worst view of a brick."""
    clean_max = float(np.quantile(s_norm, 0.90))
    cand = np.unique(np.r_[s_norm, s_bad])
    best = max(cand, key=lambda t: ((s_bad >= t).mean() + (s_norm < t).mean()) / 2)
    defect_min = float(max(best, clean_max))
    return dict(clean_max=round(clean_max, 4), defect_min=round(defect_min, 4),
                at_defect_min=dict(marks_caught=round(float((s_bad >= defect_min).mean()), 3),
                                   normal_flagged=round(float((s_norm >= defect_min).mean()), 3)),
                at_clean_max=dict(normal_clean=round(float((s_norm <= clean_max).mean()), 3),
                                  marks_called_clean=round(float((s_bad <= clean_max).mean()), 3)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path.home() / "so101-data-local/station_capture")
    p.add_argument("--labels", type=Path, default=LABELS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cls-base", default="yolo11n-cls.pt")
    p.add_argument("--cls-epochs", type=int, default=40)
    p.add_argument("--coreset", type=float, default=0.1)
    p.add_argument("--synth", type=int, default=150, help="synthetic marks per defect class (0: none)")
    p.add_argument("--mask", nargs="?", const="station", default=None, choices=("station", "yolo"),
                   help="mask every crop to the brick (background black): station (= bare --mask) or yolo")
    p.add_argument("--device", default="cpu", help="cpu, or a CUDA device (0) for the classifier + PatchCore fit")
    p.add_argument("--mix-masked", type=Path, default=None,
                   help="classifier only: also train on these masked crops (another run's masked_crops cache, e.g. "
                        "station_mask cut-outs next to --mask yolo), so it does not depend on one cut-out")
    p.add_argument("--seed", type=int, default=0, help="training seed (classifier, synthetic marks, PatchCore)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tmp", default=None)
    p.add_argument("--skip", default="", help="comma list: cls, patchcore, final_cls, final_patchcore")
    a = p.parse_args()
    global SEED
    SEED = a.seed
    skip = set(filter(None, a.skip.split(",")))
    a.out.mkdir(parents=True, exist_ok=True)
    labels = json.loads(a.labels.read_text())
    items = load_items(a.data, labels)
    if a.mask:
        used = mask_items(items, a.out / "masked_crops", a.mask)
        print("masked crops:", used, flush=True)
    mix = []
    if a.mix_masked:
        import copy
        mix = copy.deepcopy(load_items(a.data, labels))
        for it in mix:
            it["path"], it["tag"] = a.mix_masked / it["run_label"] / (it["path"].stem + ".png"), "mix_"
        assert all(it["path"].is_file() for it in mix), "--mix-masked: missing masked crops"
        print(f"classifier also on {len(mix)} crops from {a.mix_masked}", flush=True)
    summary = json.loads((a.out / "summary.json").read_text()) if (a.out / "summary.json").exists() else {}
    summary["data"] = dict(source=str(a.data), labels=str(a.labels), crops=len(items),
                           per_class={c: sum(it["cls"] == c for it in items) for c in CLASSES},
                           left_out_ambiguous=sum(it["cls"] is None for it in items),
                           bricks=len({it["brick"] for it in items}), val_bricks=labels["val_bricks"])
    print(json.dumps(summary["data"], indent=1), flush=True)

    def save():
        (a.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))

    if "cls" not in skip:
        t0 = time.time()
        counts = build_cls_dir(items + mix, a.out / "cls_data_split", ("train",), a.synth)
        print("classifier split:", counts, flush=True)
        w = train_cls(a.out / "cls_data_split", a.out / "cls", "split", a)
        ev = eval_cls(w, items)
        (a.out / "cls_split_eval.json").write_text(json.dumps(ev, indent=1))
        summary["cls_split"] = dict(counts=counts, weights=str(w), minutes=round((time.time() - t0) / 60, 1),
                                    **{k: v for k, v in ev.items() if k != "rows"})
        save()
        print("classifier on val bricks:", json.dumps({k: summary["cls_split"][k] for k in
                                                         ("views", "accuracy", "per_class_recall", "confusion")}), flush=True)

    if "patchcore" not in skip:
        t0 = time.time()
        good_train = [it["path"] for it in items if it["run_label"] == "good" and it["split"] == "train"]
        normal = [it for it in items if it["cls"] == "good" and not (it["run_label"] == "good" and it["split"] == "train")]
        bad = [it for it in items if it["mark"]]
        vg = [it["path"] for it in normal if it["split"] == "val"]
        vb = [it["path"] for it in bad if it["split"] == "val"]
        model, engine, work = fit_patchcore(good_train, vg, vb, a)
        xml = export_patchcore(model, engine, a.out / "patchcore_split")
        s_n, s_b = ov_scores(xml, [it["path"] for it in normal]), ov_scores(xml, [it["path"] for it in bad])
        y = [0] * len(s_n) + [1] * len(s_b)
        s = np.r_[s_n, s_b]
        held_good = np.array([it["run_label"] == "good" for it in normal])
        per_brick = {}
        for it, sc in list(zip(normal, s_n)) + list(zip(bad, s_b)):
            per_brick.setdefault(it["brick"], []).append(float(sc))
        b_truth = {b: any(it["mark"] for it in items if it["brick"] == b) for b in per_brick}
        summary["patchcore_split"] = dict(
            fit_on=len(good_train), normal_views=len(s_n), mark_views=len(s_b), auroc_views=auroc(y, s),
            auroc_heldout_good_vs_marks=auroc([0] * int(held_good.sum()) + [1] * len(s_b), np.r_[s_n[held_good], s_b]),
            auroc_bricks_max_view=auroc([int(b_truth[b]) for b in per_brick], [max(v) for v in per_brick.values()]),
            normal_quantiles=np.round(np.quantile(s_n, [0.5, 0.9, 0.99, 1.0]), 3).tolist(),
            mark_quantiles=np.round(np.quantile(s_b, [0.0, 0.1, 0.5, 0.9]), 3).tolist(),
            calibration=calibrate(s_n, s_b), minutes=round((time.time() - t0) / 60, 1),
            per_brick_max={b: round(max(v), 3) for b, v in sorted(per_brick.items())})
        (a.out / "patchcore_split_scores.json").write_text(json.dumps(
            {"normal": {it["path"].stem: round(float(x), 4) for it, x in zip(normal, s_n)},
             "mark": {it["path"].stem: round(float(x), 4) for it, x in zip(bad, s_b)}}, indent=1))
        shutil.rmtree(work, ignore_errors=True)
        save()
        print("patchcore split:", json.dumps({k: v for k, v in summary["patchcore_split"].items() if k != "per_brick_max"}),
              flush=True)

    if "final_cls" not in skip:
        t0 = time.time()
        counts = build_cls_dir(items + mix, a.out / "cls_data_all", ("train", "val"), a.synth)
        w = train_cls(a.out / "cls_data_all", a.out / "cls", "final", a)
        from ultralytics import YOLO
        ovdir = Path(YOLO(str(w)).export(format="openvino", imgsz=224, half=False))
        if a.mask:  # src/chain/inspect_auto.py masks the classifier's input when this file says so
            for d in (w.parent, ovdir):
                (d / "preprocess.json").write_text(json.dumps({"mask": a.mask}))
        summary["cls_final"] = dict(counts=counts, weights=str(w), openvino=str(ovdir),
                                    minutes=round((time.time() - t0) / 60, 1))
        save()
    if "final_patchcore" not in skip:
        t0 = time.time()
        good_all = [it["path"] for it in items if it["run_label"] == "good"]
        normal = [it["path"] for it in items if it["cls"] == "good" and it["run_label"] != "good"]
        bad = [it["path"] for it in items if it["mark"]]
        model, engine, work = fit_patchcore(good_all, normal, bad, a)
        xml = export_patchcore(model, engine, a.out / "patchcore_final")
        s_n, s_b = ov_scores(xml, normal), ov_scores(xml, bad)
        cal = calibrate(s_n, s_b)
        n_items = [it for it in items if it["cls"] == "good" and it["run_label"] != "good"]
        b_items = [it for it in items if it["mark"]]
        q99 = calibrate_q99(s_n, n_items, b_items, s_b)
        cal["q99"] = q99
        if a.mask:   # v2_masked's deployed rule (q90 / q99 of the clean views of the defect bricks)
            cal_note = (f"PatchCore pred_score on {a.mask}-masked crops (inspect_auto applies it because of \"mask\"). "
                        "clean_max = 90th, defect_min = 99th percentile of the clean views of the defect bricks (never "
                        "fitted on); high defect_min on purpose: the chain takes the worst of 18 views, the classifier "
                        "names circle/cross.")
            thr = dict(clean_max=q99["clean_max"], defect_min=q99["defect_min"])
        else:
            cal_note = ("from the clean views of the defect bricks (normal) and the views with a mark; both were the "
                        "normalisation set of this model, so the split model's numbers are the honest ones")
            thr = dict(clean_max=cal["clean_max"], defect_min=cal["defect_min"])
        (xml.parent / "calibration.json").write_text(json.dumps(dict(**thr, note=cal_note,
                                                                    **({"mask": a.mask} if a.mask else {})), indent=1))
        summary["patchcore_final"] = dict(fit_on=len(good_all), openvino=str(xml), calibration=cal,
                                          auroc_views_on_its_val=auroc([0] * len(s_n) + [1] * len(s_b), np.r_[s_n, s_b]),
                                          minutes=round((time.time() - t0) / 60, 1))
        shutil.rmtree(work, ignore_errors=True)
        save()
    print("final:", json.dumps({k: summary.get(k) for k in ("cls_final", "patchcore_final")}, default=str), flush=True)


if __name__ == "__main__":
    sys.exit(main())
