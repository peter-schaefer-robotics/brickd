"""PatchCore (Anomalib) refitted on the station camera's own views of plain bricks, on the real setup and in the simulation.

Anomalib learns what its camera sees. Fitted on other pictures (rendered training crops with simulated sensor noise,
another station, other light) it scores plain bricks too high. In the simulation that sent 10 of 15 good bricks to the
reject box (runs/sorter_r5_smoke). The refit takes the crops exactly as the sorter cuts them at runtime
(Inspector.crop around the detector's box) and fits PatchCore on the plain ones.

    # on the real setup, 1: plain bricks held by the arm at the station pose; a crop every 0.5 s (camera from site.yaml)
    python -m src.sorter.refit capture --models runs/vision_v6 --out datasets/refit/station/good --lock --show
    #          2: 20+ crops of marked bricks the same way (they set the threshold; required)
    python -m src.sorter.refit capture --models runs/vision_v6 --out datasets/refit/station/mark --lock --show
    #          3: fit, check, export; the result is a full model folder for the sorter (--models runs/site_v1)
    python -m src.sorter.refit fit --crops datasets/refit/station --base runs/vision_v6 --out runs/site_v1

    # in the simulation: crops from sorter runs with --capture (src/sorter/modal_eval.py), refit on Modal
    modal run src/sorter/refit.py::sim --tag sorter_capture_v6 --base vision_v6 --out vision_v6r

crops/<truth>/*.jpg: the 'good' crops are split by brick into fit (80 %) and validation (20 %); crops in any other
folder but 'hidden' (a marked brick whose mark that view does not show) only validate. Anomalib picks the threshold
on validation (F1-optimal; with plain crops only, the highest plain score) and normalizes the scores so that it
sits at 0.5, as the sorter expects. <out>/patchcore/refit.json holds the validation numbers and suggested_sure:
0.1 above the highest plain validation score (0.6-0.9), the score at which one view alone makes a brick defective
(configs/site.yaml: sure: auto).
"""
import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

try:
    import modal
except ImportError:  # on the real setup the fit runs locally; Modal is only for the simulation test
    modal = None

SIZE, CORESET, BACKBONE, SEED = 256, 0.02, 'wide_resnet50_2', 0
MAX_FIT = 600   # plain crops to fit on at most (coreset sampling grows with the patch count)


def brick_of(path):
    """Crops are named <scene or session>_<brick>_<view>.jpg: everything before the view number is one brick."""
    return path.stem.rsplit('_', 1)[0]


def split(crops):
    crops = Path(crops)
    good = sorted((crops / 'good').glob('*.jpg'))
    bricks = sorted({brick_of(p) for p in good})
    rng = np.random.default_rng(SEED)
    rng.shuffle(bricks)
    held = set(bricks[:max(1, len(bricks) // 5)])
    fit = [p for p in good if brick_of(p) not in held]
    if len(fit) > MAX_FIT:
        fit = [fit[i] for i in sorted(rng.choice(len(fit), MAX_FIT, replace=False))]
    val_good = [p for p in good if brick_of(p) in held]
    marked = [p for d in sorted(crops.iterdir()) if d.is_dir() and d.name not in ('good', 'hidden') for p in sorted(d.glob('*.jpg'))]
    return fit, val_good, marked


def fit(crops, out, base=None, allow_plain_only=False):
    """Fit PatchCore on the plain crops, export it to OpenVINO in <out>/patchcore and copy the base run's detector
    and classifier next to it. Returns the validation report. Marked crops are required: with plain crops alone the
    threshold is just the highest plain score, and the score scale above it is arbitrary."""
    import cv2
    import torch
    from anomalib.data import Folder
    from anomalib.deploy import ExportType
    from anomalib.engine import Engine
    from anomalib.models import Patchcore
    from lightning.pytorch import seed_everything
    out = Path(out)
    fit_crops, val_good, marked = split(crops)
    if len(fit_crops) < 20 or not val_good:
        raise SystemExit(f'{len(fit_crops)} plain crops to fit on and {len(val_good)} to validate: capture more (50+ is good)')
    if len(marked) < 10 and not allow_plain_only:
        raise SystemExit(f'{len(marked)} crops of marked bricks: capture 20 or more (crops/mark), or pass --allow-plain-only')
    root = Path(tempfile.mkdtemp(prefix='refit_'))
    for files, folder in ((fit_crops, 'train/good'), (val_good, 'val/good'), (marked, 'val/marked')):
        (root / folder).mkdir(parents=True, exist_ok=True)
        for p in files:
            shutil.copy2(p, root / folder / f'{p.parent.name}_{p.name}')
    seed_everything(SEED)
    dm = Folder(name='station_refit', root=root, normal_dir='train/good', normal_test_dir='val/good',
                abnormal_dir='val/marked' if marked else None, val_split_mode='same_as_test',
                train_batch_size=16, eval_batch_size=16, num_workers=0, seed=SEED)
    model = Patchcore(backbone=BACKBONE, coreset_sampling_ratio=CORESET,
                      pre_processor=Patchcore.configure_pre_processor(image_size=(SIZE, SIZE)))
    engine = Engine(accelerator='gpu' if torch.cuda.is_available() else 'cpu', default_root_dir=root / 'anomalib')
    t0 = time.time()
    engine.fit(model=model, datamodule=dm)
    metrics = engine.test(model=model, datamodule=dm)  # the threshold goes into the export
    if (out / 'patchcore').exists():
        shutil.rmtree(out / 'patchcore')
    engine.export(model=model, export_type=ExportType.OPENVINO, export_root=out / 'patchcore', input_size=(SIZE, SIZE),
                  onnx_kwargs={'dynamic_axes': {}})
    if base:
        for part in ('detect/weights/best_openvino_model', 'classify/weights/best_openvino_model'):
            if Path(base, part).exists() and Path(base).resolve() != out.resolve():
                shutil.copytree(Path(base, part), out / part, dirs_exist_ok=True)
    # the exported model on the validation crops, as the sorter runs it
    import openvino as ov
    compiled = ov.Core().compile_model(str(out / 'patchcore/weights/openvino/model.xml'), 'CPU')
    port = compiled.output('pred_score')

    def score(p):
        x = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        x = cv2.resize(x, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        return float(np.asarray(compiled([x.transpose(2, 0, 1)[None]])[port]).ravel()[0])
    g = np.array([score(p) for p in val_good])
    m = np.array([score(p) for p in marked]) if marked else np.zeros(0)
    share = lambda v, t: round(float(np.mean(v > t)), 3) if len(v) else None
    report = {'fit_crops': len(fit_crops), 'val_plain': len(val_good), 'val_marked': len(marked),
              'fit_minutes': round((time.time() - t0) / 60, 1),
              'anomalib_test': {k: round(float(v), 4) for k, v in (metrics[0] if metrics else {}).items()},
              'plain_scores': {'median': round(float(np.median(g)), 3), 'p95': round(float(np.percentile(g, 95)), 3),
                               'max': round(float(g.max()), 3), 'above_0.4': share(g, .4), 'above_0.5': share(g, .5), 'above_0.6': share(g, .6)},
              'marked_scores': {'median': round(float(np.median(m)), 3), 'above_0.4': share(m, .4), 'above_0.5': share(m, .5),
                                'above_0.6': share(m, .6)} if len(m) else None}
    # 'sure' (a view that alone makes the brick defective): above every plain validation crop, with a margin for
    # plain views at runtime that score higher than any in the small validation set
    report['suggested_sure'] = round(float(np.clip(g.max() + .1, .6, .9)), 2)
    if len(m):
        from sklearn.metrics import roc_auc_score
        report['auroc'] = round(float(roc_auc_score(np.r_[np.zeros(len(g)), np.ones(len(m))], np.r_[g, m])), 4)
    (out / 'patchcore/refit.json').write_text(json.dumps(report, indent=1))
    shutil.rmtree(root, ignore_errors=True)
    return report


def open_camera(camera=None, lock=False):
    """The station camera as configs/site.yaml describes it (device, resolution), unless `camera` names another
    device. lock: after the automatic exposure and focus have settled (2 s), switch both to manual so they stay
    fixed (backend-dependent; check the printed values)."""
    import cv2
    from src.sorter.site import SITE, load
    cfg = (load(SITE).get('cameras') or {}).get('inspect', {}) if SITE.exists() else {}
    device = camera if camera is not None else cfg.get('device', 0)
    cap = cv2.VideoCapture(int(device) if str(device).isdigit() else device)
    if cfg.get('width'):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg['width'])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg['height'])
    if lock:
        t0 = time.time()
        while time.time() - t0 < 2:
            cap.read()
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # V4L2's "manual"; other backends may differ
    print(f'camera {device}: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}, '
          f'autofocus {cap.get(cv2.CAP_PROP_AUTOFOCUS)}, auto exposure {cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)}, '
          f'exposure {cap.get(cv2.CAP_PROP_EXPOSURE)}, focus {cap.get(cv2.CAP_PROP_FOCUS)}')
    return cap


def capture(camera, models, out, every=0.5, count=200, show=False, lock=False):
    """Crops of the brick in front of a camera, as the sorter cuts them: the detector's brick box nearest the image
    centre, squared with the runtime margin. One every `every` seconds until `count`. Hold the brick with the arm at
    the station pose (teleoperated, or the sorter's station routine): fingers in place of the jaws are the kind of
    difference that broke Anomalib on earlier real images."""
    import cv2
    from src.vision.train import Inspector
    insp = Inspector(Path(models), 'CPU')
    cap = open_camera(camera, lock)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    session = time.strftime('%H%M%S')
    saved, last = 0, 0.
    while saved < count:
        ok, bgr = cap.read()
        if not ok:
            raise SystemExit(f'camera {camera} gives no picture')
        rgb = bgr[..., ::-1].copy()
        box, _ = insp.find_brick(rgb)
        if show:
            view = bgr.copy()
            if box is not None:
                cv2.rectangle(view, tuple(int(v) for v in box[:2]), tuple(int(v) for v in box[2:]), (0, 255, 0), 2)
            cv2.imshow('capture (q to stop)', view)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        if box is None or time.time() - last < every:
            continue
        crop = Inspector.crop(rgb, box)
        cv2.imwrite(str(out / f'site{session}_{saved // 10}_{saved % 10}.jpg'), crop[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved, last = saved + 1, time.time()
        print(f'{saved}/{count}', end='\r', flush=True)
    cap.release()
    print(f'{saved} crops in {out} (every 10 crops count as one brick for the validation split: change bricks often)')


if modal is not None:
    app = modal.App('so101-refit')
    volume = modal.Volume.from_name('so101-vision')
    image = (modal.Image.debian_slim(python_version='3.12').apt_install('libgl1', 'libglib2.0-0')
             .uv_pip_install('torch==2.10.0', 'torchvision==0.25.0', 'anomalib[openvino]==2.7.1', 'openvino==2026.3.1',
                             'opencv-python-headless', 'scikit-learn'))

    @app.function(image=image, gpu='A10G', cpu=4.0, memory=16384, volumes={'/vol': volume}, timeout=3600)
    def refit_remote(tag: str, base: str, out: str):
        volume.reload()
        report = fit(f'/vol/evals/{tag}/crops', f'/vol/runs/{out}', f'/vol/runs/{base}', allow_plain_only=True)
        volume.commit()
        return report

    @app.local_entrypoint()
    def sim(tag: str = 'sorter_capture_v6', base: str = 'vision_v6', out: str = 'vision_v6r'):
        print(json.dumps(refit_remote.remote(tag, base, out), indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=['capture', 'fit'])
    p.add_argument('--camera', help='capture: OpenCV camera index or video file (default: the inspect camera in configs/site.yaml)')
    p.add_argument('--lock', action='store_true', help='capture: fix exposure and focus after they settled')
    p.add_argument('--allow-plain-only', action='store_true', help='fit: without crops of marked bricks (not advised)')
    p.add_argument('--models', default='runs/vision_v6', help='capture: the detector that finds the brick')
    p.add_argument('--every', type=float, default=0.5)
    p.add_argument('--count', type=int, default=200)
    p.add_argument('--show', action='store_true')
    p.add_argument('--crops', default='datasets/refit/station', help='fit: folder with good/ and optionally marked crops')
    p.add_argument('--base', default='runs/vision_v6', help='fit: the run whose detector and classifier go along')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    if a.what == 'capture':
        capture(a.camera, a.models, a.out, a.every, a.count, a.show, a.lock)
    else:
        print(json.dumps(fit(a.crops, a.out, a.base, a.allow_plain_only), indent=1))


if __name__ == '__main__':
    main()
