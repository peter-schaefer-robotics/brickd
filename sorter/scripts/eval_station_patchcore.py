#!/usr/bin/env python3
"""Compare PatchCore models on the station capture crops (the 18 views per brick that station_capture.py takes).

    ~/so101-vla-env/bin/python eval_station_patchcore.py \
        --model v1=~/so101-models/station_inspection_v1/patchcore \
        --model v2_masked=~/so101-models/station_inspection_v2_masked/patchcore \
        --model m0909=~/so101-models/station_patchcore_0909

Every model folder holds an Anomalib OpenVINO export (model.xml + model.bin; input 1x3x256x256 RGB in [0, 1], output
pred_score) and, where its trainer wrote one, calibration.json (clean_max, defect_min, "mask": "station") or info.json.
Crops are scored the way the chain's src/chain/inspect_auto.py does at run time: station-masked when the calibration
asks for it (the model folder's own code/station_mask.py, i.e. the training-time mask, or with --mask-colour the
chain's colour-aware src/perception/station_mask.py), resized to 256, RGB / 255.

A brick is judged by its worst view (the chain's rule) and, for comparison, by the mean of its 3 highest views.
Bricks: crops/<label>/<run>_b<NN>-<colour><shape>_t<tilt>_r<roll>.jpg; label good, circle or cross. Six bricks of the
circle/cross runs show no mark in any view (station_inspection_v1 README): they are left out of the defect side.
Note what each model was fitted on: the station_inspection models on all 11 good bricks (their good-brick scores are
optimistic), the 09:09 model on 8 of them (3 held out, --held). Defect bricks were never in any memory bank.
"""
import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

NO_MARK = {'1206_004750_b02', '1206_005759_b02', '1206_005759_b03', '1206_011114_b03', '1206_011114_b05',
           '1206_011916_b04'}
HELD_0909 = {'1206_000723_b01', '1206_001647_b01', '1206_001647_b02'}  # good bricks the 09:09 model never saw


def auroc(neg, pos):
    """P(score of a positive > score of a negative), ties half (Mann-Whitney)."""
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    if not len(neg) or not len(pos):
        return float('nan')
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def load_mask_fn(model_dir, colour_aware):
    # colour-aware: the chain's src/perception/station_mask.py (main, 05:18), copied next to this script on the laptop
    p = Path(__file__).with_name('station_mask_main.py') if colour_aware else model_dir.parent / 'code' / 'station_mask.py'
    if colour_aware:
        spec = importlib.util.spec_from_file_location('station_mask_main', p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.station_mask
    spec = importlib.util.spec_from_file_location('station_mask_train', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return lambda bgr, colour=None: mod.station_mask(bgr)


class Model:
    def __init__(self, name, folder, mask_colour=False):
        import openvino as ov
        self.name, self.dir = name, Path(folder).expanduser()
        xml = self.dir / 'model.xml' if (self.dir / 'model.xml').exists() else next(self.dir.rglob('model.xml'))
        core = ov.Core()
        self.net = core.compile_model(core.read_model(str(xml)), 'CPU')
        outs = list(self.net.outputs)
        named = [o for o in outs if any('pred_score' in n for n in o.get_names())]
        self.out = named[0] if named else min(outs, key=lambda o: int(np.prod(o.get_partial_shape().get_min_shape())))
        cal = self.dir / 'calibration.json'
        c = json.loads(cal.read_text()) if cal.exists() else {}
        self.clean_max, self.defect_min = c.get('clean_max'), c.get('defect_min')
        self.mask = c.get('mask') == 'station'
        self.mask_fn = load_mask_fn(self.dir, mask_colour) if self.mask else None
        self.label = name + (' (+colour mask)' if self.mask and mask_colour else '')

    def score(self, bgr, colour):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.mask:
            rgb = rgb.copy()
            rgb[~self.mask_fn(bgr, colour)] = 0
        x = (cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        return float(np.asarray(self.net([x])[self.out]).ravel()[0])


def parse(stem):
    brick, rest = stem.split('-', 1)
    look = rest.split('_t')[0]
    for shape in ('2x4', '2x2', '1x2', '1x4', '2x3'):
        if look.endswith(shape):
            return brick, look[:-len(shape)], shape
    return brick, look, '?'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--crops', type=Path, default=Path.home() / 'so101-data/station_capture/crops')
    p.add_argument('--model', action='append', required=True, help='name=folder (repeat)')
    p.add_argument('--mask-colour', action='store_true', help='also score masked models with the colour-aware mask')
    p.add_argument('--out', type=Path, default=Path.home() / 'so101-data/station_capture/eval_patchcore.json')
    a = p.parse_args()
    views = []
    for label in ('good', 'circle', 'cross'):
        for f in sorted((a.crops / label).glob('*.jpg')):
            brick, colour, shape = parse(f.stem)
            views.append(dict(path=f, label=label, brick=brick, colour=colour, shape=shape))
    print(f'{len(views)} views of {len({v["brick"] for v in views})} bricks')
    models = []
    for spec in a.model:
        name, folder = spec.split('=', 1)
        models.append(Model(name, folder))
        if a.mask_colour and models[-1].mask:
            models.append(Model(name, folder, mask_colour=True))
    report = {}
    for m in models:
        per = defaultdict(list)
        for v in views:
            per[(v['brick'], v['label'])].append(m.score(cv2.imread(str(v['path'])), v['colour']))
        bricks = {k: dict(worst=max(s), top3=float(np.mean(sorted(s)[-3:])), views=len(s)) for k, s in per.items()}
        good = {k: b for k, b in bricks.items() if k[1] == 'good'}
        bad = {k: b for k, b in bricks.items() if k[1] != 'good' and k[0] not in NO_MARK}
        r = dict(auroc_worst=auroc([b['worst'] for b in good.values()], [b['worst'] for b in bad.values()]),
                 auroc_top3=auroc([b['top3'] for b in good.values()], [b['top3'] for b in bad.values()]),
                 auroc_worst_vs_unseen_good=auroc([b['worst'] for k, b in good.items() if k[0] in HELD_0909],
                                                   [b['worst'] for b in bad.values()]),
                 good_bricks=len(good), marked_bricks=len(bad),
                 good_worst=sorted(round(b['worst'], 3) for b in good.values()),
                 marked_worst=sorted(round(b['worst'], 3) for b in bad.values()))
        if m.defect_min is not None:
            r['thresholds'] = dict(clean_max=m.clean_max, defect_min=m.defect_min)
            r['marked_flagged_defect'] = sum(b['worst'] >= m.defect_min for b in bad.values())
            r['good_flagged_defect'] = sum(b['worst'] >= m.defect_min for b in good.values())
            r['good_passed_clean'] = sum(b['worst'] <= m.clean_max for b in good.values())
            r['marked_uncertain'] = sum(m.clean_max < b['worst'] < m.defect_min for b in bad.values())
        report[m.label] = r
        print(f"\n{m.label}: brick AUROC worst-view {r['auroc_worst']:.2f}, top-3 mean {r['auroc_top3']:.2f}, "
              f"vs the 3 good bricks the 09:09 model never saw {r['auroc_worst_vs_unseen_good']:.2f}  "
              f"({r['good_bricks']} good, {r['marked_bricks']} marked bricks)")
        print(f"  worst view, good bricks:   {r['good_worst']}")
        print(f"  worst view, marked bricks: {r['marked_worst']}")
        if 'thresholds' in r:
            print(f"  at clean <= {m.clean_max}, defect >= {m.defect_min}: marked flagged {r['marked_flagged_defect']}/"
                  f"{r['marked_bricks']} (uncertain {r['marked_uncertain']}), good flagged {r['good_flagged_defect']}/"
                  f"{r['good_bricks']}, good passed {r['good_passed_clean']}/{r['good_bricks']}")
    a.out.write_text(json.dumps(report, indent=1))
    print(f'\nsaved {a.out}')


if __name__ == '__main__':
    main()
