"""Offline evaluation of a sim-trained LeRobot policy on held-out REAL data (NEVER trained on).

Loads the real 68-episode Physical AI Studio dataset (IntelHack/so101-real-build-68),
samples evenly spaced frames across episodes, runs the policy open-loop on real RGB frames
(top, side, hand) + real RANGE_M100_100 state + real task prompt, and reports:
- Per-joint and overall action MAE (in RANGE_M100_100 units)
- Action-delta cosine similarity at k=1 and k=10 steps (direction-of-motion agreement)
- 3D TCP position error (mm) via MuJoCo FK using follower_arm_2026-12-05.json
- Per-task breakdown ('Pick, Place' vs 'Pick, Inspect, Place')

Usage:
  python -m src.eval.real_offline_eval --checkpoint <pretrained_model> \
      --dataset-root /data/real_build_68 --samples 180 --out real_eval.json
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
import torch

from src.common import PROMPT_COMBINED
from src.sim.real_align import (
    JOINTS_SHORT,
    ROOT,
    annotate_top_source_goal,
    build68_markers,
    build68_top_warp,
    calibrated_top_warp,
    grasp_release_from_gripper,
    nominal_top_calibration,
    rad_from_m100,
    warp_top_down,
    world_to_topdown_pixel,
)


class AlignedLeRobotPolicy:
    """LeRobot 0.7 policy wrapper that matches camera keys strictly by name (top, side, hand)."""

    def __init__(self, path: str, device: str = "cuda"):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.device = device
        self.cfg = PreTrainedConfig.from_pretrained(path)
        self.cfg.device = device
        self.policy = get_policy_class(self.cfg.type).from_pretrained(path, config=self.cfg).to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            self.cfg,
            pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.image_keys = list(self.cfg.image_features)

    def predict_chunk(self, images: dict[str, np.ndarray], task: str, state: np.ndarray) -> np.ndarray:
        batch = {
            "observation.state": torch.as_tensor(state, dtype=torch.float32),
            "task": task,
        }
        for key in self.image_keys:
            cam = key.split(".")[-1]
            if cam not in images:
                raise KeyError(f"Policy expects camera {cam!r} ({key}), got {list(images)}")
            img = images[cam]
            shape = self.cfg.image_features[key].shape  # (C, H, W)
            if img.shape[:2] != (shape[1], shape[2]):
                img = cv2.resize(img, (shape[2], shape[1]), interpolation=cv2.INTER_AREA)
            batch[key] = torch.as_tensor(img).permute(2, 0, 1).float() / 255.0
        batch = self.pre(batch)
        with torch.inference_mode():
            out = self.policy.predict_action_chunk(batch)
        out = self.post(out)
        arr = out.float().cpu().numpy() if hasattr(out, "cpu") else np.asarray(out, dtype=np.float32)
        return arr.reshape(-1, arr.shape[-1])[:, :6]


def _fk_tcp(model, data, qidx, site_id, q_rad: np.ndarray) -> np.ndarray:
    data.qpos[qidx] = q_rad
    mj.mj_kinematics(model, data)
    return data.site_xpos[site_id].copy()


def _cos_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> float | None:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < eps or nb < eps:
        return None
    return float(np.dot(a, b) / (na * nb))


def _compute_real_ep_source_goal(dataset_root: Path, model, data, qidx, site_id, legacy: bool = False) -> dict[int, tuple[tuple[int, int] | None, tuple[int, int] | None]]:
    """For each real 'Pick, Place' episode, derive source grasp & goal release pixels on Top camera via FK."""
    import glob
    import pyarrow.parquet as pq

    tasks_tbl = pq.read_table(dataset_root / "meta/tasks.parquet").to_pydict()
    pick_place_ids = {int(tid) for tid, name in zip(tasks_tbl["task_index"], tasks_tbl["task"]) if name == "Pick, Place"}
    files = sorted(glob.glob(str(dataset_root / "data/chunk-*/*.parquet")))
    S = np.concatenate([np.array(pq.read_table(f)["observation.state"].to_pylist(), dtype=np.float64) for f in files])
    E = np.concatenate([np.array(pq.read_table(f)["episode_index"].to_pylist(), dtype=np.int64) for f in files])
    T = np.concatenate([np.array(pq.read_table(f)["task_index"].to_pylist(), dtype=np.int64) for f in files])

    ep_markers: dict[int, tuple[tuple[int, int] | None, tuple[int, int] | None]] = {}
    for ep in np.unique(E):
        idx = np.where(E == ep)[0]
        if int(T[idx[0]]) not in pick_place_ids:
            continue
        se = S[idx]
        ge = se[:, 5]
        ev = None if legacy else grasp_release_from_gripper(ge)
        if ev is not None:
            src_i, dst_i = ev
        else:  # legacy (pre 2026-12-05 13:40): fixed threshold, misses most episodes -> 1/3, 2/3 fallback
            c_idx = np.where((ge[:-1] > 25) & (ge[1:] <= 25))[0]
            o_idx = np.where((ge[:-1] <= 25) & (ge[1:] > 25))[0]
            src_i = int(c_idx[0]) if len(c_idx) else len(se) // 3
            dst_i = int(o_idx[-1]) if len(o_idx) else (2 * len(se)) // 3
        src_xyz = _fk_tcp(model, data, qidx, site_id, rad_from_m100(se[src_i]))
        dst_xyz = _fk_tcp(model, data, qidx, site_id, rad_from_m100(se[dst_i]))
        ep_markers[int(ep)] = (
            world_to_topdown_pixel(src_xyz[:2]),
            world_to_topdown_pixel(dst_xyz[:2]),
        )
    return ep_markers


def evaluate_real(
    policy: AlignedLeRobotPolicy,
    dataset_root: Path,
    *,
    samples: int = 180,
    horizon_delta: int = 10,
    episodes: list[int] | None = None,
    legacy_inputs: bool = False,
) -> dict:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    model = mj.MjModel.from_xml_path(str(ROOT / "assets/so101/menagerie/so101.xml"))
    data = mj.MjData(model)
    qidx = np.array([model.jnt_qposadr[model.joint(j).id] for j in JOINTS_SHORT])
    site_id = model.site("gripperframe").id

    # Filter strictly to 'Pick, Place' episodes (never trained on) and annotate source/goal on top view
    ep_markers = _compute_real_ep_source_goal(dataset_root, model, data, qidx, site_id, legacy=legacy_inputs)
    if not legacy_inputs:  # corrected camera registration + image-detected markers (configs/calibration/real_build68_top_correction.json)
        corr = build68_markers()
        ep_markers = {e: corr[e] for e in ep_markers if e in corr}
    if episodes:
        ep_markers = {e: v for e, v in ep_markers.items() if e in set(episodes)}
    ds = LeRobotDataset(repo_id="IntelHack/so101-real-build-68", root=dataset_root, video_backend="pyav")
    ep_col = np.asarray(ds.hf_dataset["episode_index"])
    valid_idxs = np.where(np.isin(ep_col, list(ep_markers.keys())))[0]
    valid_idxs = valid_idxs[valid_idxs < len(ds) - horizon_delta]
    pick_pos = np.linspace(0, len(valid_idxs) - 1, min(samples, len(valid_idxs)), dtype=int)
    idxs = valid_idxs[pick_pos]

    abs_err_1 = []
    abs_err_k = []
    cos_1 = []
    cos_k = []
    tcp_err_1_mm = []
    tcp_err_k_mm = []
    lat_ms = []
    by_task = defaultdict(lambda: {"abs_err_1": [], "abs_err_k": [], "cos_k": [], "tcp_err_k_mm": []})

    for idx in idxs:
        item = ds[int(idx)]
        item_k = ds[int(idx) + horizon_delta]
        ep_id = int(item["episode_index"])
        same_ep = ep_id == int(item_k["episode_index"])

        state = item["observation.state"].numpy().astype(np.float32)
        gt_a1 = item["action"].numpy().astype(np.float32)
        task = PROMPT_COMBINED

        imgs = {}
        for cam in ("top", "side", "hand"):
            t = item[f"observation.images.{cam}"]  # (C, H, W) float [0, 1]
            imgs[cam] = (t.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        if legacy_inputs:
            K_top, T_top = nominal_top_calibration()
            imgs["top"] = warp_top_down(imgs["top"], K_top, T_top)
        else:
            imgs["top"] = build68_top_warp(imgs["top"])
        src_uv, dst_uv = ep_markers[ep_id]
        imgs["top"] = annotate_top_source_goal(imgs["top"], src_uv=src_uv, dst_uv=dst_uv)

        t0 = time.perf_counter()
        chunk = policy.predict_chunk(imgs, task, state)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        pred_a1 = chunk[0]
        e1 = np.abs(pred_a1 - gt_a1)
        abs_err_1.append(e1)
        by_task[task]["abs_err_1"].append(e1)

        c1 = _cos_sim(pred_a1[:5] - state[:5], gt_a1[:5] - state[:5])
        if c1 is not None:
            cos_1.append(c1)

        p_tcp1 = _fk_tcp(model, data, qidx, site_id, rad_from_m100(pred_a1))
        g_tcp1 = _fk_tcp(model, data, qidx, site_id, rad_from_m100(gt_a1))
        tcp_err_1_mm.append(float(np.linalg.norm(p_tcp1 - g_tcp1) * 1000.0))

        if same_ep and len(chunk) > horizon_delta:
            gt_ak = item_k["action"].numpy().astype(np.float32)
            pred_ak = chunk[horizon_delta]
            ek = np.abs(pred_ak - gt_ak)
            abs_err_k.append(ek)
            by_task[task]["abs_err_k"].append(ek)

            ck = _cos_sim(pred_ak[:5] - state[:5], gt_ak[:5] - state[:5])
            if ck is not None:
                cos_k.append(ck)
                by_task[task]["cos_k"].append(ck)

            p_tcpk = _fk_tcp(model, data, qidx, site_id, rad_from_m100(pred_ak))
            g_tcpk = _fk_tcp(model, data, qidx, site_id, rad_from_m100(gt_ak))
            tk_mm = float(np.linalg.norm(p_tcpk - g_tcpk) * 1000.0)
            tcp_err_k_mm.append(tk_mm)
            by_task[task]["tcp_err_k_mm"].append(tk_mm)

    e1_arr = np.asarray(abs_err_1)
    ek_arr = np.asarray(abs_err_k) if abs_err_k else e1_arr

    per_task = {}
    for task, d in by_task.items():
        per_task[task] = {
            "n": len(d["abs_err_1"]),
            "mae_m100_step1": round(float(np.mean(d["abs_err_1"])), 3),
            "mae_m100_stepK": round(float(np.mean(d["abs_err_k"])), 3) if d["abs_err_k"] else None,
            "delta_cos_stepK": round(float(np.mean(d["cos_k"])), 4) if d["cos_k"] else None,
            "tcp_err_mm_stepK": round(float(np.mean(d["tcp_err_k_mm"])), 2) if d["tcp_err_k_mm"] else None,
        }

    return {
        "samples": len(abs_err_1),
        "horizon_delta": horizon_delta,
        "mae_m100_step1": round(float(e1_arr.mean()), 3),
        "mae_m100_stepK": round(float(ek_arr.mean()), 3),
        "per_joint_mae_step1": {j: round(float(v), 3) for j, v in zip(JOINTS_SHORT, e1_arr.mean(0))},
        "per_joint_mae_stepK": {j: round(float(v), 3) for j, v in zip(JOINTS_SHORT, ek_arr.mean(0))},
        "delta_cos_step1": round(float(np.mean(cos_1)), 4) if cos_1 else None,
        "delta_cos_stepK": round(float(np.mean(cos_k)), 4) if cos_k else None,
        "tcp_err_mm_step1": round(float(np.mean(tcp_err_1_mm)), 2),
        "tcp_err_mm_stepK": round(float(np.mean(tcp_err_k_mm)), 2) if tcp_err_k_mm else None,
        "latency_ms_median": round(float(np.median(lat_ms)), 1) if lat_ms else None,
        "per_task": per_task,
    }


def evaluate_prebaked(policy: AlignedLeRobotPolicy, dataset_root: Path, *, samples: int = 360, horizon_delta: int = 10) -> dict:
    """Offline eval on a dataset whose images are already in policy format (v3 test set: warped + marked top,
    cropped side, hand) and whose per-episode task is the prompt (PICK / PLACE). Reported overall and per task."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    model = mj.MjModel.from_xml_path(str(ROOT / "assets/so101/menagerie/so101.xml"))
    data = mj.MjData(model)
    qidx = np.array([model.jnt_qposadr[model.joint(j).id] for j in JOINTS_SHORT])
    site_id = model.site("gripperframe").id
    ds = LeRobotDataset(repo_id="local/prebaked", root=dataset_root, video_backend="pyav")
    ep_col = np.asarray(ds.hf_dataset["episode_index"])
    valid = np.array([i for i in range(len(ds) - horizon_delta) if ep_col[i] == ep_col[i + horizon_delta]])
    idxs = valid[np.linspace(0, len(valid) - 1, min(samples, len(valid)), dtype=int)]
    by = defaultdict(lambda: {"e1": [], "ek": [], "cos": [], "tcp1": [], "tcpk": []})
    lat = []
    for idx in idxs:
        item, item_k = ds[int(idx)], ds[int(idx) + horizon_delta]
        state = item["observation.state"].numpy().astype(np.float32)
        gt1, gtk = item["action"].numpy().astype(np.float32), item_k["action"].numpy().astype(np.float32)
        imgs = {cam: (item[f"observation.images.{cam}"].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
                for cam in ("top", "side", "hand")}
        task = item["task"]
        t0 = time.perf_counter()
        chunk = policy.predict_chunk(imgs, task, state)
        lat.append((time.perf_counter() - t0) * 1000.0)
        for key in (task, "all"):
            b = by[key]
            b["e1"].append(np.abs(chunk[0] - gt1)); b["ek"].append(np.abs(chunk[horizon_delta] - gtk))
            c = _cos_sim(chunk[horizon_delta][:5] - state[:5], gtk[:5] - state[:5])
            if c is not None:
                b["cos"].append(c)
            fk = lambda a: _fk_tcp(model, data, qidx, site_id, rad_from_m100(a))
            b["tcp1"].append(float(np.linalg.norm(fk(chunk[0]) - fk(gt1)) * 1000.0))
            b["tcpk"].append(float(np.linalg.norm(fk(chunk[horizon_delta]) - fk(gtk)) * 1000.0))
    summ = lambda b: {"n": len(b["e1"]), "mae_m100_step1": round(float(np.mean(b["e1"])), 3),
                      "mae_m100_stepK": round(float(np.mean(b["ek"])), 3),
                      "per_joint_mae_stepK": {j: round(float(v), 3) for j, v in zip(JOINTS_SHORT, np.mean(b["ek"], 0))},
                      "delta_cos_stepK": round(float(np.mean(b["cos"])), 4) if b["cos"] else None,
                      "tcp_err_mm_step1": round(float(np.mean(b["tcp1"])), 2), "tcp_err_mm_stepK": round(float(np.mean(b["tcpk"])), 2)}
    res = summ(by["all"])
    res.update(samples=len(idxs), horizon_delta=horizon_delta, latency_ms_median=round(float(np.median(lat)), 1),
               per_task={k: summ(v) for k, v in by.items() if k != "all"}, inputs="prebaked")
    res["grasp_window"] = _grasp_window_eval(policy, ds, ep_col, model, data, qidx, site_id, horizon_delta)
    return res


def _grasp_window_eval(policy, ds, ep_col, model, data, qidx, site_id, horizon_delta, window: int = 30, stride: int = 3):
    """TCP error in the last second before the gripper closes (PICK episodes) or opens (PLACE episodes): the moment
    that decides a grasp (jaw clearance ~ +-11.6 mm). Event from the episode's own gripper state."""
    out = defaultdict(lambda: {"tcp1": [], "tcpk": [], "grip_err": []})
    states = np.asarray(ds.hf_dataset["observation.state"])
    fk = lambda a: _fk_tcp(model, data, qidx, site_id, rad_from_m100(a))
    for e in np.unique(ep_col):
        idx = np.where(ep_col == e)[0]
        g = np.convolve(states[idx, 5], np.ones(5) / 5, mode="same")
        task = ds[int(idx[0])]["task"]
        lo, hi = np.percentile(g, 5), g.max()
        mid = lo + 0.5 * (hi - lo)
        if "pick up" in task:      # last open -> closed crossing
            cr = np.where((g[:-1] >= mid) & (g[1:] < mid))[0]
        else:                      # first opening above the held plateau
            plateau = float(np.median(g[:15]))
            cr = np.where((g[:-1] < plateau + 0.5 * (hi - plateau)) & (g[1:] >= plateau + 0.5 * (hi - plateau)))[0] if hi - plateau > 3 else []
        if len(cr) == 0:
            continue
        ev = int(cr[-1] if "pick up" in task else cr[0])
        for t in range(max(0, ev - window), ev, stride):
            if t + horizon_delta >= len(idx):
                break
            item, item_k = ds[int(idx[t])], ds[int(idx[t + horizon_delta])]
            imgs = {cam: (item[f"observation.images.{cam}"].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
                    for cam in ("top", "side", "hand")}
            chunk = policy.predict_chunk(imgs, task, item["observation.state"].numpy().astype(np.float32))
            gt1, gtk = item["action"].numpy(), item_k["action"].numpy()
            o = out["pick" if "pick up" in task else "place"]
            o["tcp1"].append(float(np.linalg.norm(fk(chunk[0]) - fk(gt1)) * 1000))
            o["tcpk"].append(float(np.linalg.norm(fk(chunk[horizon_delta]) - fk(gtk)) * 1000))
            o["grip_err"].append(float(abs(chunk[horizon_delta][5] - gtk[5])))
    return {k: {"n": len(v["tcp1"]), "tcp_err_mm_step1": round(float(np.mean(v["tcp1"])), 2),
                "tcp_err_mm_stepK": round(float(np.mean(v["tcpk"])), 2),
                "within_11p6mm_stepK": round(float(np.mean(np.array(v["tcpk"]) <= 11.6)), 3),
                "gripper_abs_err_stepK": round(float(np.mean(v["grip_err"])), 2)} for k, v in out.items() if v["tcp1"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=180)
    ap.add_argument("--horizon-delta", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", default="", help="comma list of real episode ids (e.g. the held-out split)")
    ap.add_argument("--prebaked", action="store_true", help="dataset images already in policy format, task per episode (v3 test set)")
    ap.add_argument("--legacy-inputs", action="store_true", help="old nominal top warp + threshold markers (pre 2026-12-05 13:40)")
    args = ap.parse_args()

    t0 = time.time()
    policy = AlignedLeRobotPolicy(args.checkpoint, args.device)
    eps = [int(x) for x in args.episodes.split(",") if x.strip()] or None
    if args.prebaked:
        res = evaluate_prebaked(policy, args.dataset_root, samples=args.samples, horizon_delta=args.horizon_delta)
    else:
        res = evaluate_real(policy, args.dataset_root, samples=args.samples, horizon_delta=args.horizon_delta,
                            episodes=eps, legacy_inputs=args.legacy_inputs)
    res["checkpoint"] = str(args.checkpoint)
    res["episodes"] = eps
    res["inputs"] = "legacy" if args.legacy_inputs else "calibrated"
    res["eval_seconds"] = round(time.time() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print("REAL_EVAL", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
