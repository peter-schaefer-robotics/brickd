"""PatchCore verdict for a brick at the inspection station: is it good, defect or uncertain?

The closed loop (station_capture.py --inspect DIR) scores the 18 side-camera crops the station sweep takes
(station_capture.side_crop, 256x256) with an Anomalib PatchCore OpenVINO export and judges the brick by its worst view,
as the chain's src/chain/inspect_auto.py does: defect at or above calibration.json's defect_min, good at or below
clean_max, uncertain in between.

Masking: a model whose calibration.json says "mask": "station" was fitted on crops with everything but the held brick
black. Its folder's own code/station_mask.py (the training-time mask) is used. The chain's newer colour-aware mask
(src/perception/station_mask.py with the brick's colour) does not match that training: on the 558 station crops it
flagged 4 of 11 good bricks (eval_station_patchcore.py, 2026-12-06 09:45), the training mask none.

Model folders on the robot laptop: ~/so101-models/station_inspection_v2_masked/patchcore (recommended),
station_inspection_v1/patchcore (no mask).
"""
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np


class Inspector:
    def __init__(self, folder, device='CPU'):
        import openvino as ov
        self.dir = Path(folder).expanduser()
        xml = self.dir / 'model.xml'
        if not xml.exists():
            raise SystemExit(f'--inspect {self.dir}: no model.xml there')
        core = ov.Core()
        self.net = core.compile_model(core.read_model(str(xml)), device)
        outs = list(self.net.outputs)
        named = [o for o in outs if any('pred_score' in n for n in o.get_names())]
        self.out = named[0] if named else min(outs, key=lambda o: int(np.prod(o.get_partial_shape().get_min_shape())))
        cal = self.dir / 'calibration.json'
        if not cal.exists():
            raise SystemExit(f'--inspect {self.dir}: no calibration.json (clean_max, defect_min) next to the model')
        c = json.loads(cal.read_text())
        self.clean_max, self.defect_min = float(c['clean_max']), float(c['defect_min'])
        self.mask_fn = None
        if c.get('mask') == 'station':
            code = self.dir.parent / 'code' / 'station_mask.py'
            if not code.exists():
                raise SystemExit(f'--inspect {self.dir}: calibration.json asks for the station mask, {code} is missing')
            spec = importlib.util.spec_from_file_location('station_mask_train', code)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.mask_fn = mod.station_mask
        self.name = f"{self.dir.parent.name}/{self.dir.name}"

    def score(self, crop_bgr):
        """pred_score of one side crop (BGR, any size; resized to 256)."""
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        if self.mask_fn is not None:
            rgb = rgb.copy()
            rgb[~self.mask_fn(crop_bgr)] = 0
        x = (cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        return float(np.asarray(self.net([x])[self.out]).ravel()[0])

    def verdict(self, scores):
        """('good' | 'defect' | 'uncertain', worst score) from the views' scores."""
        if not len(scores):
            return 'uncertain', float('nan')
        worst = float(max(scores))
        v = 'defect' if worst >= self.defect_min else 'good' if worst <= self.clean_max else 'uncertain'
        return v, worst

    def describe(self):
        return (f'PatchCore {self.name}: good <= {self.clean_max:.3f}, defect >= {self.defect_min:.3f} (worst of the '
                f'views){", station mask" if self.mask_fn else ""}')
