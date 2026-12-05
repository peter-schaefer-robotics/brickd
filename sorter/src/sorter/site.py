"""The real setup's settings (configs/site.yaml) applied to the sorter: receptacle colours and the class -> box rule
table, the decision thresholds, the decider and the overhead pre-sort mode. Camera devices and the model folder are
returned for the runner that opens the cameras.

    python -m src.sorter.site --check                    # what the sorter will use, and what is still missing
    python -m src.sorter.site --check --site other.yaml
    python -m src.sorter.site --hue top.png --box 300 200 380 260   # a receptacle's hue, for receptacles: in the file

In the simulation nothing calls apply(): the defaults in the modules are the simulation's values.
"""
import argparse
import json
from pathlib import Path

import yaml

SITE = Path(__file__).resolve().parents[2] / 'configs' / 'site.yaml'


def load(path=SITE):
    return yaml.safe_load(Path(path).read_text()) or {}


def apply(path=SITE):
    """Set the sorter's module settings from the site file; returns the file's content."""
    from src.sorter import anomaly, pipeline
    from src.vision import train
    cfg = load(path)
    rec = cfg.get('receptacles') or {}
    if rec:
        pipeline.HUES.clear()
        pipeline.HUES.update({role: float(r['hue']) for role, r in rec.items()})
        pipeline.BIN_FOR.clear()  # everything not listed (unsure included) goes to bin_reject
        pipeline.BIN_FOR.update({c: role for role, r in rec.items() if role != 'bin_reject' for c in r.get('classes', [])})
    pipeline.HUE_TOL = float(cfg.get('hue_tolerance', pipeline.HUE_TOL))
    refitted = (Path(cfg.get('models', '')) / 'patchcore/refit.json').exists()
    decider = cfg.get('decider', pipeline.DECIDER)
    if decider == 'auto':  # PatchCore decides only once it is refitted on this station's views
        decider = 'anomalib' if refitted else 'classifier'
    pipeline.DECIDER = decider
    pipeline.TRIAGE = cfg.get('triage', pipeline.TRIAGE)
    th = cfg.get('thresholds') or {}
    pc, cl = dict(th.get('patchcore') or {}), th.get('classifier') or {}
    if pc.get('sure') == 'auto':  # from the refit on the real setup: just above every plain validation crop
        refit = Path(cfg.get('models', '')) / 'patchcore/refit.json'
        pc['sure'] = json.loads(refit.read_text()).get('suggested_sure', anomaly.PC_SURE) if refit.exists() else anomaly.PC_SURE
    anomaly.PC_SURE, anomaly.PC_HIGH, anomaly.PC_LOW = (float(pc.get(k, d)) for k, d in
                                                        (('sure', anomaly.PC_SURE), ('high', anomaly.PC_HIGH), ('low', anomaly.PC_LOW)))
    anomaly.CLS_SURE = float(cl.get('sure', anomaly.CLS_SURE))
    anomaly.STRONG = float(cl.get('strong', anomaly.STRONG))
    anomaly.CLS_GOOD = float(cl.get('good_mean', anomaly.CLS_GOOD))
    anomaly.CIRCLE_MIN = float(cl.get('circle_min', anomaly.CIRCLE_MIN))
    anomaly.CLS_CLEARS = cl.get('clears_up_to', anomaly.CLS_CLEARS)
    if anomaly.CLS_CLEARS not in ('high', 'sure'):
        raise ValueError(f"thresholds.classifier.clears_up_to must be 'high' or 'sure', got {anomaly.CLS_CLEARS!r}")
    train.DET_CONF = float(th.get('detector_conf', train.DET_CONF))
    if not anomaly.PC_LOW < 0.5 < anomaly.PC_HIGH <= anomaly.PC_SURE:
        raise ValueError(f'PatchCore thresholds must keep low < 0.5 < high <= sure, got {anomaly.PC_LOW}, {anomaly.PC_HIGH}, {anomaly.PC_SURE}')
    return cfg


def check(path=SITE):
    """Apply the file and say what the sorter will use, and what is still to be filled in."""
    from src.sorter import anomaly, pipeline
    from src.sorter.calibrate import SITE_FILE
    cfg = apply(path)
    print(f'receptacles (hue +- {pipeline.HUE_TOL:.0f} deg): {pipeline.HUES}')
    print(f'class -> box: {pipeline.BIN_FOR}, anything else -> bin_reject')
    hues = sorted(pipeline.HUES.values())
    gaps = [min(abs(a - b), 360 - abs(a - b)) for i, a in enumerate(hues) for b in hues[i + 1:]]
    if gaps and min(gaps) < 2 * pipeline.HUE_TOL:
        print(f'  WARNING: two receptacle hues lie {min(gaps):.0f} deg apart, closer than twice the tolerance')
    refitted = (Path(cfg.get('models', '')) / 'patchcore/refit.json').exists()
    if pipeline.DECIDER == 'anomalib' and not refitted:
        print('  WARNING: Anomalib decides with a PatchCore that was not refitted on this station: expect plain bricks '
              'in the reject box (refit first: src/sorter/refit.py)')
    elif pipeline.DECIDER == 'classifier':
        print('  WARNING: the classifier decides; Anomalib only logs its signal (shadow). Refit PatchCore (src/sorter/refit.py)'
              ' so that Anomalib decides, as the challenge asks')
    print(f'decider {pipeline.DECIDER}, overhead pre-sort {pipeline.TRIAGE}; PatchCore sure/high/low '
          f'{anomaly.PC_SURE}/{anomaly.PC_HIGH}/{anomaly.PC_LOW}; classifier sure {anomaly.CLS_SURE}, strong {anomaly.STRONG}, '
          f'good mean {anomaly.CLS_GOOD}, clears PatchCore up to {anomaly.CLS_CLEARS}')
    models = Path(cfg.get('models', 'runs/vision_v6'))
    needed = ['detect/weights/best_openvino_model/best.xml', 'classify/weights/best_openvino_model/best.xml',
              'patchcore/weights/openvino/model.xml']
    missing = [n for n in needed if not (models / n).exists()]
    print(f'models {models}: ' + ('complete' if not missing else f'MISSING {missing}'))
    refit = models / 'patchcore/refit.json'
    print(f'  PatchCore refitted on the real setup: {"yes, " + refit.read_text()[:200] if refit.exists() else "no (src/sorter/refit.py)"}')
    cams = cfg.get('cameras') or {}
    for name, c in cams.items():
        unset = c.get('device') in (None, '', 'realsense:')
        print(f'camera {name}: {c}' + ('  <- set the device' if unset else ''))
    poses = yaml.safe_load(SITE_FILE.read_text()).get('cameras', {}) if SITE_FILE.exists() else {}
    for name in ('top', 'inspect'):
        print(f'  {name} pose from ChArUco: ' + ('yes' if 'pos' in poses.get(name, {}) else 'no (python -m src.sorter.calibrate image ...)'))


def hue_of(image, box):
    """Hue (degrees, 0-360) of the saturated pixels in a box of an image, as the sorter measures receptacles
    (OpenCV's full-range HSV), and the share of pixels that are saturated enough to count."""
    import cv2
    import numpy as np
    x0, y0, x1, y1 = box
    hsv = cv2.cvtColor(cv2.imread(str(image))[y0:y1, x0:x1], cv2.COLOR_BGR2HSV_FULL).reshape(-1, 3).astype(float)
    sat = hsv[:, 1] > 60
    if not sat.any():
        return None, 0.
    ang = np.radians(hsv[sat, 0] * 360 / 256)  # circular mean: red wraps around 0
    return float(np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360), float(sat.mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--site', default=str(SITE))
    p.add_argument('--check', action='store_true')
    p.add_argument('--hue', help='an image of the receptacles (e.g. from the top camera)')
    p.add_argument('--box', type=int, nargs=4, help='x0 y0 x1 y1 of one receptacle in that image')
    a = p.parse_args()
    if a.hue:
        hue, share = hue_of(a.hue, a.box)
        print(f'hue {hue:.0f} deg ({share:.0%} of the box saturated enough)' if hue is not None else 'no saturated pixels in the box')
    else:
        check(a.site)


if __name__ == '__main__':
    main()
