"""Station-inspection models (YOLO11n-cls mark classifier + PatchCore) trained on one Modal L4 (owner 2026-12-06:
"eval on the other cutouts ... run on them as they're better" -> v3_yolo on the side-view YOLO-seg cut-outs).

The masking runs where the seg model is (scripts/train_defect_models.py --mask yolo fills <out>/masked_crops, cached);
this job gets the original crops (for the file list / labels) + the masked copies as ONE tar on the volume and runs
train_defect_models.py unchanged in the container:
    tar cf v3_input.tar -C ~/so101-data-local station_capture/crops -C <repo>/so101-lab/runs/defect_models/station_v3_yolo masked_crops
    modal volume create so101-inspection
    modal volume put so101-inspection v3_input.tar /data/v3_input.tar
    modal run scripts/modal_defect_models.py --name smoke --args "--cls-epochs 1 --skip final_cls,final_patchcore"
    modal run --detach scripts/modal_defect_models.py --name v3_yolo --args "--coreset 0.01 --synth 150"
    modal volume get so101-inspection /runs/v3_yolo ./station_v3_yolo_modal
Everything lands in /runs/<name>/ (summary.json, cls/split + cls/final with best.pt + best_openvino_model,
patchcore_split + patchcore_final with OpenVINO model + calibration.json, train.log).
"""
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
app = modal.App("so101-inspection")
vol = modal.Volume.from_name("so101-inspection", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("libgl1", "libglib2.0-0")
         .uv_pip_install("torch==2.10.0", "torchvision==0.25.0", "anomalib==2.8.0", "ultralytics==8.4.227",
                         "openvino==2026.4.1", "lightning==2.6.6", "scikit-learn", "opencv-python-headless", "numpy",
                         "onnx==1.23.2", "onnxscript==0.7.2", "timm==1.0.31", "FrEIA==0.2", "kornia==0.9.2",
                         "einops", "omegaconf", "jsonargparse[signatures]", "rich", "pandas", "scipy", "matplotlib")
         .add_local_file(HERE / "train_defect_models.py", "/app/scripts/train_defect_models.py")
         .add_local_file(HERE.parent / "configs/defect_labels/station_capture_2026-12-06.json",
                         "/app/configs/defect_labels/station_capture_2026-12-06.json"))


@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=3600, cpu=8, memory=32768)
def train(name: str, args: str = "", tar: str = "/data/v3_input.tar", mask: str = "yolo"):
    t0 = time.time()
    work = Path("/tmp/w")
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(f"/vol{tar}") as tf:
        tf.extractall(work / "in", filter="data")
    out = work / "out"
    out.mkdir()
    shutil.copytree(work / "in/masked_crops", out / "masked_crops")
    cmd = ["python", "/app/scripts/train_defect_models.py", "--data", str(work / "in/station_capture"),
           "--out", str(out), "--mask", mask, "--device", "0", "--workers", "6", "--tmp", "/tmp", *args.split()]
    print(" ".join(cmd), flush=True)
    dest = Path("/vol/runs") / name
    dest.mkdir(parents=True, exist_ok=True)
    with open(out / "train.log", "w") as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/app")
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line)
        rc = p.wait()
    # results without the masked crops / symlinked split folders (those are rebuilt from the tar)
    for d in out.iterdir():
        if d.name in ("masked_crops", "cls_data_split", "cls_data_all"):
            continue
        if d.is_dir():
            shutil.copytree(d, dest / d.name, symlinks=False, dirs_exist_ok=True)
        else:
            shutil.copy2(d, dest / d.name)
    vol.commit()
    print(f"rc={rc} in {(time.time() - t0) / 60:.1f} min -> {dest}", flush=True)
    return rc


@app.local_entrypoint()
def main(name: str = "smoke", args: str = "", tar: str = "/data/v3_input.tar", mask: str = "yolo"):
    print("rc", train.remote(name, args, tar, mask))


@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=3600, cpu=8, memory=32768)
def seeds(runs: str, name: str = "seeds"):
    """Classifier-only split runs (no PatchCore, no final) for a noise estimate: runs = "station:0,yolo:1,..." with
    tars /data/v2_station_input.tar (station) and /data/v3_input.tar (yolo). -> {run: held-out metrics}."""
    import json
    res = {}
    tars = {"station": "/vol/data/v2_station_input.tar", "yolo": "/vol/data/v3_input.tar"}
    for run in runs.split(","):
        mask, seed = run.split(":")
        work = Path(f"/tmp/{mask}_{seed}")
        with tarfile.open(tars[mask]) as tf:
            tf.extractall(work / "in", filter="data")
        out = work / "out"
        out.mkdir()
        shutil.copytree(work / "in/masked_crops", out / "masked_crops")
        cmd = ["python", "/app/scripts/train_defect_models.py", "--data", str(work / "in/station_capture"), "--out",
               str(out), "--mask", mask, "--device", "0", "--workers", "6", "--seed", seed, "--synth", "150",
               "--skip", "patchcore,final_cls,final_patchcore"]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd="/app")
        s = json.loads((out / "summary.json").read_text()).get("cls_split", {})
        res[run] = {k: s.get(k) for k in ("accuracy", "per_class_recall", "confusion")}
        res[run]["bricks_right"] = sum(b["ok"] for b in s.get("bricks", {}).values())
        print(run, json.dumps(res[run]), "rc", r.returncode, flush=True)
    dest = Path("/vol/runs") / name
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "seeds.json").write_text(json.dumps(res, indent=1))
    vol.commit()
    return res


@app.local_entrypoint()
def sweep(runs: str = "station:0,station:1,station:2,yolo:1,yolo:2", name: str = "seeds"):
    print(seeds.remote(runs, name))
