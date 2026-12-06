"""Side-view YOLO-seg cut-out vs station_mask (owner 2026-12-06), on the robot laptop's CPU. No camera, no arm.

1. hard cases: lime / emerald bricks, the white jaw across the brick, the brick low in the crop, and the crops whose
   station_mask label was dropped -> one picture (crop | station_mask | YOLO) + IoU per group on the test split.
2. classifier replay: every chain side crop of the day through AutoInspector (station_inspection_v2_masked) with
   (a) the station_mask cut-out and (b) the YOLO cut-out (SO101_INSPECT_CUTOUT=yolo, fallback station_mask);
   per-view and per-brick labels, mark_p, agreement.

    SO101_SIDE_SEG_DEVICE=ov-cpu ~/so101-vla-env/bin/python scripts/side_seg_eval.py --out ~/so101-data/side_seg_eval_v1
"""
from __future__ import annotations

import argparse, csv, json, os, sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(LAB / "scripts"))
from src.perception.station_mask import station_mask  # noqa: E402
from src.perception import side_seg  # noqa: E402
import side_seg_prep as prep  # noqa: E402


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def ov(img, m, cap, col=(0, 255, 0), plain=False):
    t = img.copy()
    if plain:
        pass
    elif m is not None:
        t[~m] = (t[~m] * 0.35).astype(np.uint8)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(t, cs, -1, col, 2)
    else:
        cv2.putText(t, "nothing", (60, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    t = cv2.resize(t, (200, 200), interpolation=cv2.INTER_AREA)
    cv2.putText(t, cap, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
    cv2.putText(t, cap, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    return t


def white_in_hull(img, m):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    w = (hsv[..., 1] < 45) & (hsv[..., 2] > 150)
    return float((w & m).sum() / max(1, m.sum()))


def hard_cases(ds: Path, seg, out: Path, per=6):
    meta = list(csv.DictReader(open(ds / "meta.csv")))
    rows = []
    for r in meta:
        sp = r["split"]
        f = ds / ("images" if r["kept"] == "1" else "dropped") / (sp if r["kept"] == "1" else "") / f"{r['id']}.png"
        if not f.is_file():
            continue
        img = cv2.imread(str(f))
        st = station_mask(img, None)
        lab = (cv2.imread(str(ds / "masks" / sp / f"{r['id']}.png"), 0) > 0) if r["kept"] == "1" else None
        y = seg(img)
        hue = int(r["hue"])
        ys = np.nonzero(st)[0]
        groups = []
        if 28 <= hue <= 50:
            groups.append("lime")
        if 62 <= hue <= 92:
            groups.append("emerald")
        if st.mean() < 0.999 and ys.size and ys.mean() / img.shape[0] > 0.70:
            groups.append("low in crop")
        if st.mean() < 0.999 and white_in_hull(img, st) > 0.12:
            groups.append("jaw across")
        if r["kept"] == "0":
            groups.append("label dropped")
        rows.append(dict(id=r["id"], group=r["group"], split=sp, kept=r["kept"], groups=groups, img=img, st=st, y=y,
                         iou_y_st=iou(y, st) if y is not None else 0.0, reason=r["reason"],
                         white=white_in_hull(img, st) if st.mean() < 0.999 else 0, low=float(ys.mean() / 256) if ys.size else 0))
    summary = {}
    for g in ("lime", "emerald", "low in crop", "jaw across", "label dropped", "all"):
        sel = [r for r in rows if (g == "all" or g in r["groups"])]
        test = [r for r in sel if r["split"] == "test" and r["kept"] == "1"]
        summary[g] = {"n_all_splits": len(sel), "n_test": len(test),
                      "test_iou_yolo_vs_label": round(float(np.mean([r["iou_y_st"] for r in test])), 4) if test else None,
                      "test_found": sum(r["y"] is not None for r in test)}
    # picture: per group, test/val crops first (unseen by training), lowest YOLO-vs-label agreement first + some typical
    lines = []
    for g in ("lime", "emerald", "jaw across", "low in crop", "label dropped"):
        sel = [r for r in rows if g in r["groups"]]
        unseen = [r for r in sel if r["split"] in ("test", "val")] or sel
        if g == "jaw across":
            unseen = sorted(unseen, key=lambda r: -r["white"])
        elif g == "low in crop":
            unseen = sorted(unseen, key=lambda r: -r["low"])
        elif g != "label dropped":
            unseen = sorted(unseen, key=lambda r: r["iou_y_st"])[:per // 2] + \
                     sorted(unseen, key=lambda r: r["iou_y_st"])[len(unseen) // 2:len(unseen) // 2 + per - per // 2]
        used, picked = Counter(), []
        for r in unseen:                                   # at most 2 crops of one brick folder per group
            if used[r["group"]] < 2:
                used[r["group"]] += 1
                picked.append(r)
        for r in picked[:per]:
            lines.append(np.hstack([ov(r["img"], None, f"{g}: {r['id'][3:26]}", plain=True),
                                    ov(r["img"], r["st"], f"station_mask {r['split']}", (0, 200, 255)),
                                    ov(r["img"], r["y"], f"YOLO IoU {r['iou_y_st']:.2f}")]))
    # 2 triplets per row
    tiles = [np.pad(l, ((0, 4), (0, 8), (0, 0))) for l in lines]
    rws = [np.hstack(tiles[i:i + 2] + [np.zeros_like(tiles[0])] * (2 - len(tiles[i:i + 2]))) for i in range(0, len(tiles), 2)]
    cv2.imwrite(str(out / "hard_cases.jpg"), np.vstack(rws), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return summary


def replay(day: Path, out: Path, cls: str, pc: str):
    from src.chain.inspect_auto import AutoInspector, report
    insp = AutoInspector(cls, pc, device="CPU", cls_device="cpu")
    items, _ = prep.collect_chain(day)
    views = defaultdict(lambda: {"station": defaultdict(list), "yolo": defaultdict(list)})
    rows = []
    for it in items:
        rgb = cv2.cvtColor(it["img"], cv2.COLOR_BGR2RGB)
        d, n = it["id"][3:].rsplit("_", 1)
        fr = json.loads((day / d / "frames.json").read_text())
        view = next((f.get("view", "") for f in fr if int(f.get("n", -1)) == int(n)), "")
        res = {}
        masks = {}
        for mode in ("station", "yolo"):
            os.environ["SO101_INSPECT_CUTOUT"] = mode
            res[mode] = insp.inspect(rgb, None)
            res[mode]["cutout"] = insp.last_cutout
            masks[mode] = insp.last_mask.copy()
            views[d][mode][view].append(rgb)
        rows.append(dict(id=it["id"], dir=d, how=it["how"], view=view, colour=it["colour"],
                         mask_iou=round(iou(masks["station"], masks["yolo"]), 3),
                         **{f"{m}_{k}": res[m][k] for m in res for k in ("label", "mark", "mark_p", "clean_p", "anomaly", "cutout")}))
    os.environ.pop("SO101_INSPECT_CUTOUT", None)
    with open(out / "replay_views.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bricks = []
    for d, vv in views.items():
        rep = {}
        decide = "combined"
        rj = day / d / "report.json"
        if rj.is_file() and str(json.loads(rj.read_text()).get("decide", "")).startswith("yolo"):
            decide = "yolo"
        for mode in ("station", "yolo"):
            os.environ["SO101_INSPECT_CUTOUT"] = mode
            rep[mode] = report(insp, d, list(vv[mode].items()), decide=decide)
        recorded = json.loads(rj.read_text()).get("label") if rj.is_file() else None
        bricks.append(dict(dir=d, decide=decide, recorded=recorded, station=rep["station"]["label"], yolo=rep["yolo"]["label"],
                           station_score=rep["station"]["score"], yolo_score=rep["yolo"]["score"]))
    os.environ.pop("SO101_INSPECT_CUTOUT", None)
    with open(out / "replay_bricks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bricks[0]))
        w.writeheader()
        w.writerows(bricks)

    def agree(rs, sub=None):
        rs = [r for r in rs if sub is None or sub(r)]
        if not rs:
            return {}
        return {"n": len(rs), "label_agree": round(np.mean([r["station_label"] == r["yolo_label"] for r in rs]), 3),
                "mark_agree": round(np.mean([r["station_mark"] == r["yolo_mark"] for r in rs]), 3),
                "mark_p_mean_abs_diff": round(float(np.mean([abs(r["station_mark_p"] - r["yolo_mark_p"]) for r in rs])), 3),
                "anomaly_mean_abs_diff": round(float(np.mean([abs(r["station_anomaly"] - r["yolo_anomaly"]) for r in rs])), 3),
                "mask_iou_mean": round(float(np.mean([r["mask_iou"] for r in rs])), 3),
                "yolo_fallbacks": sum(r["yolo_cutout"] != "yolo" for r in rs),
                "label_changes": dict(Counter(f"{r['station_label']}->{r['yolo_label']}" for r in rs
                                              if r["station_label"] != r["yolo_label"]))}
    summ = {"views_all": agree(rows), "views_input_png": agree(rows, lambda r: r["how"] == "input"),
            "views_by_label_station": dict(Counter(r["station_label"] for r in rows)),
            "views_by_label_yolo": dict(Counter(r["yolo_label"] for r in rows)),
            "bricks": {"n": len(bricks), "agree": round(np.mean([b["station"] == b["yolo"] for b in bricks]), 3),
                       "changes": [b for b in bricks if b["station"] != b["yolo"]],
                       "station_matches_recorded": sum(b["station"] == b["recorded"] for b in bricks),
                       "yolo_matches_recorded": sum(b["yolo"] == b["recorded"] for b in bricks)}}
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default=os.path.expanduser("~/so101-data/side_seg_v1"))
    ap.add_argument("--day", default=os.path.expanduser("~/so101-data/chain_inspections/2026-12-06"))
    ap.add_argument("--out", default=os.path.expanduser("~/so101-data/side_seg_eval_v1"))
    ap.add_argument("--cls", default=os.path.expanduser("~/so101-models/station_inspection_v2_masked/cls/best.pt"))
    ap.add_argument("--patchcore", default=os.path.expanduser("~/so101-models/station_inspection_v2_masked/patchcore"))
    ap.add_argument("--skip-replay", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seg = side_seg.SideSegmenter()
    res = {"model": str(seg.path), "device": seg.device, "hard_cases": hard_cases(Path(a.ds), seg, out)}
    print(json.dumps(res, indent=1), flush=True)
    if not a.skip_replay:
        res["replay"] = replay(Path(a.day), out, a.cls, a.patchcore)
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
