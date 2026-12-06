"""Side-camera held-brick segmentation dataset (owner 2026-12-06: YOLO-seg for the inspection cut-out).

Runs on the robot laptop (where the pictures are). Collects the square side crops the inspection sees:
- station_capture (~/so101-data/station_capture): raw side PNG + the crop box stored in its json -> lossless crop,
  resized to 256 like station_capture.side_crop;
- chain inspections (~/so101-data/chain_inspections/<day>): input_NN.png (exact model input, since 09:34); older
  folders only have side_NN.jpg (640x360 with the crop box drawn in red; their crop_NN.jpg is the DARKENED display
  crop, unusable) -> the crop is rebuilt from side_NN.jpg inside the red box. Hand-camera frames are skipped.
Auto-labels every crop with src.perception.station_mask(colour=None) (what the chain uses), drops labels that look
wrong, writes a YOLO-seg dataset (one class "brick"), split by brick folder (train/val/test), plus contact sheets.

    ~/so101-vla-env/bin/python scripts/side_seg_prep.py --out ~/so101-data/side_seg_v1
"""
from __future__ import annotations

import argparse, csv, glob, json, os, random, sys
from pathlib import Path

import cv2
import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from src.perception.station_mask import station_mask  # noqa: E402

SIZE = 256


def crop_box_square(bgr, box, size=SIZE):
    x0, y0, side = box
    return cv2.resize(bgr[y0:y0 + side, x0:x0 + side], (size, size), interpolation=cv2.INTER_AREA)


def red_box(side_jpg):
    """The crop box drawn on a 640x360 side_NN.jpg (cv2.rectangle (0,0,255), thickness 2) -> (x0, y0, side) there."""
    b, g, r = (side_jpg[..., i].astype(int) for i in range(3))
    red = (r > 170) & (g < 80) & (b < 80)
    H, W = red.shape
    cols, rows = red.sum(0), red.sum(1)
    cand = [x for x in range(W) if cols[x] >= 60]
    if len(cand) < 2:
        return None
    # leftmost and rightmost strong columns = the box's vertical edges
    xl, xr = min(cand), max(cand)
    side = xr - xl
    if side < 100:
        return None
    hr = [y for y in range(H) if rows[y] >= 0.5 * side]
    if hr and min(hr) <= 3 and side >= H - 4:
        y0 = 0
    elif hr:
        top, bot = min(hr), max(hr)
        y0 = top if bot - top >= side - 4 or top < H - side + 3 else bot - side
    else:
        y0 = max(0, H - side) if side >= H - 4 else None
        if y0 is None:
            return None
    side = min(side, H)
    return int(xl), int(np.clip(y0, 0, H - side)), int(side)


def label_stats(m):
    h, w = m.shape
    area = float(m.mean())
    if area <= 0:
        return dict(area=0.0, offx=1.0, offy=1.0, off=1.0, border=0.0, bottom=0.0)
    ys, xs = np.nonzero(m)
    offx, offy = float(abs(xs.mean() - w / 2) / w), float(abs(ys.mean() - h / 2) / h)
    border = np.r_[m[0], m[-1], m[:, 0], m[:, -1]]
    return dict(area=area, offx=offx, offy=offy, off=max(offx, offy), border=float(border.mean()),
                bottom=float(m[-3:].mean()))


def verdict(st, a_min, a_max, off_max, border_max, hue=-1):
    if st["area"] >= 0.999:
        return "fallback (no brick hue found)"
    if st["area"] < a_min:
        return f"area {st['area']:.2f} < {a_min}"
    if st["area"] > a_max:
        return f"area {st['area']:.2f} > {a_max}"
    if st["offx"] > off_max[0] or st["offy"] > off_max[1]:
        return f"centroid {st['offx']:.2f}/{st['offy']:.2f} off centre"
    if st["border"] > border_max:
        return f"touches {st['border']:.0%} of the border"
    if 88 <= hue <= 115 and st["bottom"] >= 0.6:
        # a blue brick held above the cyan plate: the hue mask runs into the plate (a triangle down to the corners)
        return f"blue mask spills along the bottom edge ({st['bottom']:.0%}): the cyan plate"
    return ""


def polygon(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2)
    h, w = m.shape
    return [(float(x) / w, float(y) / h) for x, y in c]


def mean_hue(bgr, m):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sel = m & (hsv[..., 1] >= 90)
    if sel.sum() < 20:
        return -1
    H = hsv[..., 0][sel].astype(float) * np.pi / 90.0
    return int(round((np.degrees(np.arctan2(np.sin(H).mean(), np.cos(H).mean())) % 360) / 2))


def collect_station(root: Path):
    out = []
    for row in csv.DictReader(open(root / "index.csv")):
        js = root / Path(row["side"]).with_name(Path(row["side"]).name.replace("_side.png", ".json"))
        side = root / row["side"]
        if not js.is_file() or not side.is_file():
            continue
        meta = json.loads(js.read_text())
        box = meta.get("crop_box_xys")
        if not box:
            continue
        bgr = cv2.imread(str(side))
        if bgr is None:
            continue
        out.append(dict(id=f"sc_{row['stem']}", source="station_capture", group=f"sc_{row['run']}_b{int(row['brick']):02d}",
                        colour=row["colour"], cls=row["label"], how="raw+box", img=crop_box_square(bgr, box)))
    return out


def collect_chain(day: Path):
    colours = {}
    if (day / "index.jsonl").is_file():
        for line in open(day / "index.jsonl"):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("colour"):
                colours[d["dir"]] = d["colour"]
    out, skipped = [], []
    for fj in sorted(day.glob("*/frames.json")):
        d = fj.parent
        if "overhead" in d.name:
            continue
        frames = json.loads(fj.read_text())
        for i, fr in enumerate(frames):
            n = int(fr.get("n", i))
            if fr.get("camera") == "hand camera" or fr.get("view") == "hand camera":
                continue
            fid = f"ci_{d.name}_{n:02d}"
            inp = d / f"input_{n:02d}.png"
            cj = d / f"crop_{n:02d}.jpg"
            sj = d / f"side_{n:02d}.jpg"
            if inp.is_file():
                img, how = cv2.imread(str(inp)), "input"
            elif sj.is_file():
                s = cv2.imread(str(sj))
                box = red_box(s)
                if box is None:
                    skipped.append((fid, "red crop box not found"))
                    continue
                x0, y0, side = box
                k = 2                                       # inside the 2 px line
                img = cv2.resize(s[y0 + k:y0 + side - k, x0 + k:x0 + side - k], (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
                how = "side_jpg+redbox"
                if cj.is_file():
                    # crop_NN.jpg = the display crop: background x0.25 where the mask was used, else the exact crop.
                    # Pixel ratio display/rebuilt ~1 (kept) or ~0.25 (darkened) everywhere when the box is right.
                    c = cv2.imread(str(cj))
                    g1 = cv2.GaussianBlur(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(float), (7, 7), 2)
                    g2 = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float), (7, 7), 2)
                    r = (g1 + 3) / (g2 + 3)
                    one, quarter = ((r > 0.75) & (r < 1.33)).mean(), ((r > 0.15) & (r < 0.42)).mean()
                    if one >= 0.9:
                        img, how = c, "crop_jpg"            # undarkened: the exact crop
                    elif one + quarter < 0.9:
                        skipped.append((fid, f"rebuilt crop does not match the display crop ({one:.2f}/{quarter:.2f})"))
                        continue
            elif cj.is_file() and np.median(cv2.imread(str(cj), 0)) >= 75:
                img, how = cv2.imread(str(cj)), "crop_jpg"  # early folders: no side picture, crops not darkened
            else:
                skipped.append((fid, "no side picture and no usable crop"))
                continue
            out.append(dict(id=fid, source="chain_inspections", group=f"ci_{d.name}", colour=colours.get(d.name, ""),
                            cls="", how=how, img=img))
    return out, skipped


def sheet(tiles, cols=16, tile=128):
    rows = []
    for r in range(0, len(tiles), cols):
        row = [cv2.resize(t, (tile, tile), interpolation=cv2.INTER_AREA) for t in tiles[r:r + cols]]
        row += [np.zeros((tile, tile, 3), np.uint8)] * (cols - len(row))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def overlay(img, m, cap, ok=True):
    t = img.copy()
    t[~m] = (t[~m] * 0.45).astype(np.uint8)
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(t, cs, -1, (0, 255, 0) if ok else (0, 0, 255), 2)
    t = cv2.resize(t, (128, 128), interpolation=cv2.INTER_AREA)
    cv2.putText(t, cap, (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 2)
    cv2.putText(t, cap, (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 255, 255), 1)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--station", default=os.path.expanduser("~/so101-data/station_capture"))
    ap.add_argument("--chain-day", default=os.path.expanduser("~/so101-data/chain_inspections/2026-12-06"))
    ap.add_argument("--out", default=os.path.expanduser("~/so101-data/side_seg_v1"))
    ap.add_argument("--area", default="0.12,0.75")
    ap.add_argument("--off-max", default="0.25,0.38",
                    help="max centroid offset x,y (fraction of the crop); the held brick often sits low in the crop")
    ap.add_argument("--border-max", type=float, default=0.5)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a_min, a_max = map(float, a.area.split(","))
    out = Path(a.out)
    items = collect_station(Path(a.station))
    ch, skipped = collect_chain(Path(a.chain_day))
    items += ch
    print(f"collected {len(items)} crops (station_capture {len(items) - len(ch)}, chain {len(ch)}), "
          f"skipped {len(skipped)} chain frames")
    # split by brick folder: groups shuffled per source, test/val fractions per source
    rng = random.Random(a.seed)
    split_of = {}
    for src in ("station_capture", "chain_inspections"):
        groups = sorted({it["group"] for it in items if it["source"] == src})
        rng.shuffle(groups)
        nt, nv = max(1, round(a.test * len(groups))), max(1, round(a.val * len(groups)))
        for i, g in enumerate(groups):
            split_of[g] = "test" if i < nt else "val" if i < nt + nv else "train"
    for sub in ("images", "labels", "masks"):
        for sp in ("train", "val", "test"):
            (out / sub / sp).mkdir(parents=True, exist_ok=True)
    (out / "dropped").mkdir(exist_ok=True)
    meta, kept_tiles, drop_tiles = [], [], []
    for it in items:
        img = it["img"]
        m = station_mask(img, None)
        st = label_stats(m)
        hue = mean_hue(img, m) if st["area"] < 0.999 else -1
        why = verdict(st, a_min, a_max, tuple(map(float, a.off_max.split(","))), a.border_max, hue)
        sp = split_of[it["group"]]
        row = dict(id=it["id"], source=it["source"], group=it["group"], split=sp, colour=it["colour"], cls=it["cls"],
                   how=it["how"], hue=hue, area=round(st["area"], 3), offx=round(st["offx"], 3), offy=round(st["offy"], 3),
                   border=round(st["border"], 3), kept=int(not why), reason=why)
        meta.append(row)
        if why:
            cv2.imwrite(str(out / "dropped" / f"{it['id']}.png"), img)
            drop_tiles.append(overlay(img, m, f"{it['id'][3:22]} {why[:18]}", ok=False))
            continue
        cv2.imwrite(str(out / "images" / sp / f"{it['id']}.png"), img)
        cv2.imwrite(str(out / "masks" / sp / f"{it['id']}.png"), m.astype(np.uint8) * 255)
        poly = polygon(m)
        (out / "labels" / sp / f"{it['id']}.txt").write_text("0 " + " ".join(f"{x:.5f} {y:.5f}" for x, y in poly) + "\n")
        kept_tiles.append(overlay(img, m, f"{sp[:2]} {it['id'][3:24]}"))
    with open(out / "meta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    with open(out / "skipped.txt", "w") as f:
        for fid, why in skipped:
            f.write(f"{fid}\t{why}\n")
    (out / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: brick\n")
    sh = out / "sheets"
    sh.mkdir(exist_ok=True)
    per = 16 * 14
    for k in range(0, len(kept_tiles), per):
        cv2.imwrite(str(sh / f"kept_{k // per:02d}.jpg"), sheet(kept_tiles[k:k + per]), [cv2.IMWRITE_JPEG_QUALITY, 82])
    if drop_tiles:
        cv2.imwrite(str(sh / "dropped.jpg"), sheet(drop_tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
    with open(out / "dropped.txt", "w") as f:
        for r in meta:
            if not r["kept"]:
                f.write(f"{r['id']}\t{r['reason']}\n")
    summ = {}
    for r in meta:
        k = (r["source"], r["split"])
        s = summ.setdefault(f"{k[0]}/{k[1]}", {"kept": 0, "dropped": 0, "groups": set()})
        s["kept" if r["kept"] else "dropped"] += 1
        s["groups"].add(r["group"])
    summ = {k: {**v, "groups": len(v["groups"])} for k, v in summ.items()}
    tot = {"kept": sum(r["kept"] for r in meta), "dropped": sum(1 - r["kept"] for r in meta),
           "skipped_chain_frames": len(skipped)}
    (out / "summary.json").write_text(json.dumps({"total": tot, "by_source_split": summ}, indent=1))
    print(json.dumps({"total": tot, "by_source_split": summ}, indent=1))


if __name__ == "__main__":
    main()
