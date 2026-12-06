"""A LeRobot checkpoint driving a MuJoCo arm: the chain's sim scene (SimRig) and the twin rehearsal (fusion.py).

Each checkpoint must be shown the views it was trained on and spoken to in its own joint units, or its actions
land centimetres off. The pairing per checkpoint (measured on the Intel laptop 2026-12-05):

    conv   "real"    Studio RANGE_M100_100 through the checkpoint's own follower calibration (real recordings)
           "m100"    src/control/lerobot_units with the hackathon calibration (sim training)
    views  "aligned" render_aligned_cameras: cut out, crosshair and circle, as the real v3 builder made them
           "raw"     the sim cameras straight out of MuJoCo, as the sim datasets recorded them
    prompt "combined"     our fixed combined prompt (the target is carried by crosshair and circle)
           "peter_pick"   "pick up the <colour> <shape> brick"   (origin/peter-dev src/sorter/demos.py, pathA)
           "peter_grasp"  "grasp the brick below the gripper"     (Peter's grasp skill)

Executed steps per chunk = the checkpoint's own n_action_steps (50 for the pi0.5 runs). Measured on
pi05_deploy_003939 (aligned scene): horizon 10 -> closest approach never under 29 mm, 25 -> 48 mm, 50 -> 15 mm
with a 53 mm lift. Cutting the chunk short restarts the approach every call, so the arm hovers and drifts.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("chain.sim_vla")

# Camera slot a checkpoint asks for -> where that view comes from. src/training/train_smolvla.py fixes the stable
# sim slots camera1=top, camera2=wrist, camera3=inspect; the real v3 builder calls the same three top/hand/side;
# the ported pi0.5 checkpoints keep openpi (base_0_rgb, *_wrist_0_rgb) or community (top_cam, wrist_cam) names.
CAM_SLOT = {"top": "top", "camera1": "top", "top_cam": "top", "base_0_rgb": "top",
            "hand": "hand", "wrist": "hand", "camera2": "hand", "wrist_cam": "hand",
            "left_wrist_0_rgb": "hand", "right_wrist_0_rgb": "hand",
            "side": "side", "inspect": "side", "camera3": "side"}
SIM_CAM = {"top": "top", "camera1": "top", "top_cam": "top", "base_0_rgb": "top",
           "wrist": "wrist", "hand": "wrist", "camera2": "wrist", "wrist_cam": "wrist",
           "left_wrist_0_rgb": "wrist", "right_wrist_0_rgb": "wrist",
           "inspect": "inspect", "side": "inspect", "camera3": "inspect"}

POLICY_DRIVE = {
    "pi05/best_000360": ("real", "aligned", "combined"),                   # sim 400 -> real pp28
    "pi05/pi05_deploy_003939": ("real", "aligned", "combined"),            # its sim parent
    "smolvla/smolvla_deploy_010000": ("real", "aligned", "combined"),
    "smolvla/smolvla_deploy_015000": ("real", "aligned", "combined"),
    "smolvla/peter_smolvla_pathA_filtered_step4000": ("real", "raw", "peter_pick"),
    "smolvla/peter_smolvla_pathA_filtered_step6000": ("real", "raw", "peter_pick"),
    "smolvla/peter_smolvla_pathA_unfiltered_step6000": ("real", "raw", "peter_pick"),
    "smolvla/peter_smolvla_sim_grasp_release_v4": ("m100", "raw", "peter_grasp"),
    "pi05/best_000572": ("m100", "raw", "combined"),                       # tiny/pi05, 50 sim picks
    "smolvla/best_000715": ("m100", "raw", "combined"),                    # tiny/smolvla, 50 sim picks
    "pi05/pi05_base": ("m100", "raw", "combined"),                         # openpi views: out of domain here
}

# Follower calibration the ACTIONS were recorded with. rig_real defaults every policy to CALIB_OLD (01:52: sim
# training + Build-68). Peter's Path A comes from a Studio 1280x720 session recorded after the 14:12
# recalibration: real_align.rad_from_m100 warns that the wrong file moves FK by centimetres.
POLICY_CALIB_1412 = {"smolvla/peter_smolvla_pathA_filtered_step4000",
                     "smolvla/peter_smolvla_pathA_filtered_step6000",
                     "smolvla/peter_smolvla_pathA_unfiltered_step6000"}


def drive_of(ckpt: str | None, policy) -> tuple[str, str, str]:
    """(joint convention, camera views, prompt kind) for a loaded checkpoint; unknown ones go by slot names."""
    known = POLICY_DRIVE.get(ckpt or "")
    if known:
        return known
    if "grabplus" in (ckpt or "") or "s4low" in (ckpt or ""):   # GRAB+ / s4-low: s4 trained on, same I/O and prompts
        return POLICY_DRIVE["smolvla/peter_smolvla_sim_grasp_release_v4"]
    if getattr(policy, "prompts", "combined") == "split":   # real v3 deploy contract: PICK prompt, crosshair only
        return ("real", "aligned", "v3_pick")
    slots = {k.split(".")[-1] for k in policy.keys}
    kind = "peter_pick" if "peter" in (ckpt or "") else "combined"
    return ("real", "aligned", kind) if {"side", "hand"} <= slots else ("m100", "raw", kind)


def calib_of(ckpt: str | None, policy):
    if ckpt in POLICY_CALIB_1412:
        from src.chain.rig_real import CALIB_1412
        return CALIB_1412
    return policy.calib


def _grip_units(calib):
    """Real m100 in `calib` <-> the training (01:52) gripper the sim's jaw angles follow, or None when `calib` is
    that file. The 14:12 recalibration moved the gripper zero ~560 ticks: 14:12 radians put the sim's closed jaws at
    m100 ~32 (rig_real.RealRig._grip_units); through raw encoder counts closed -> ~0, grasp-open -> ~21."""
    from src.chain.rig_real import CALIB_OLD
    if Path(calib).resolve() == Path(CALIB_OLD).resolve():
        return None
    from src.chain.follower import Calibration, Units
    return Units(Calibration.load(calib), Calibration.load(CALIB_OLD))


def real_to_q(m100, calib) -> np.ndarray:
    """Real m100 (rows of 6) in the follower calibration `calib` -> sim joint radians, as the chain's twin does:
    arm joints through `calib`, gripper through raw encoder counts to the training file."""
    from src.chain.rig_real import CALIB_OLD
    from src.sim.real_align import rad_from_m100
    m = np.asarray(m100, np.float64)
    q = rad_from_m100(m, calib)
    u = _grip_units(calib)
    if u is not None:
        rows = np.atleast_2d(m)
        g = np.array([rad_from_m100(u.to_policy(r.astype(np.float32)), CALIB_OLD)[5] for r in rows])
        q[..., 5] = g if m.ndim > 1 else g[0]
    return q


def q_to_real(q, calib) -> np.ndarray:
    """Inverse of real_to_q for one joint vector."""
    from src.sim.real_align import m100_from_rad
    m = np.asarray(m100_from_rad(q, calib), np.float64)
    u = _grip_units(calib)
    if u is not None:
        m[5] = float(u.to_arm(m100_from_rad(np.asarray(q, float)).astype(np.float32))[5])
    return m.astype(np.float32)


def horizon_of(policy, override: int = 0) -> int:
    return int(override) or int(getattr(policy.cfg, "n_action_steps", 0) or 50)


def prompt_for(env, name: str, kind: str) -> str:
    from src.common import PROMPT_COMBINED, PROMPT_PICK
    if kind == "v3_pick":
        return PROMPT_PICK
    if kind == "peter_grasp":
        return "grasp the brick below the gripper"
    if kind == "peter_pick":
        from src.sim.brick_colors import color_name
        b = next((x for x in env.rnd.bricks if x.name == name), None)
        shape = b.kind.split("_")[-1] if b is not None else ""
        return f"pick up the {color_name(env.model, name)} {shape} brick".replace("  ", " ")
    return PROMPT_COMBINED


def observe(env, policy, views: str, src_xy, dst_xy) -> dict:
    """The images a checkpoint wants, keyed by its own slot names."""
    from src.sim.real_align import render_aligned_cameras
    slots = [k.split(".")[-1] for k in policy.keys]
    if views == "aligned":
        rendered = render_aligned_cameras(env, bg_mode="cutout", src_xy=src_xy, dst_xy=dst_xy)
        return {s: rendered[CAM_SLOT.get(s, "top")] for s in slots}
    raw = {}
    for cam in {SIM_CAM.get(s, "top") for s in slots}:
        env.renderer.update_scene(env.data, camera=cam)
        raw[cam] = env.renderer.render().copy()
    return {s: raw[SIM_CAM.get(s, "top")] for s in slots}


def rollout(env, policy, ckpt: str | None, name: str, dst_xy, budget: int, held, *, z0: float | None = None,
            replan: int = 0, step=None, lift_mm: float = 20.0) -> dict:
    """Closed loop: chunks of the checkpoint drive env until the brick `name` is held and lifted `lift_mm`, or
    `budget` control steps pass. `held(name)` says whether the jaws hold it; `step(action)` steps the env (default
    env.step(action, observe=False)). -> {ok, detail, steps, chunks, horizon, prompt, lift_mm, min_dist_mm}."""
    from src.control.lerobot_units import to_model, to_sim
    step = step or (lambda a: env.step(a, observe=False))
    conv, views, prompt_kind = drive_of(ckpt, policy)
    calib = calib_of(ckpt, policy)
    horizon = horizon_of(policy, replan)
    prompt = prompt_for(env, name, prompt_kind)
    z0 = float(env.brick_position(name)[2]) if z0 is None else z0
    log.info("sim VLA %s: %s joints, %s views, %d actions per chunk, prompt %r, actions decoded with %s",
             ckpt, conv, views, horizon, prompt, Path(calib).name)
    steps = chunks = 0
    best, lift = np.inf, 0.0
    v3 = prompt_kind == "v3_pick"
    if v3:
        dst_xy = None                                    # v3 PICK frames show only the crosshair
    src0 = np.asarray(env.brick_position(name)[:2], float).copy()
    while steps < budget:
        # The crosshair marks where the brick is NOW (the real rig re-detects it before every inference); the v3
        # contract freezes it at task start (the arm hides the brick from the top camera during the grasp).
        src_xy = src0 if v3 else np.asarray(env.brick_position(name)[:2], float).copy()
        imgs = observe(env, policy, views, src_xy, dst_xy)
        state = q_to_real(env.q, calib) if conv == "real" else to_model(env.q, conv)
        chunk = policy.predict_chunk(imgs, prompt, state)
        joints = real_to_q(chunk, calib) if conv == "real" else to_sim(chunk, conv)
        target = np.clip(joints, *env.limits.T)
        chunks += 1
        for a in target[:horizon]:
            step(a)
            steps += 1
            p = env.brick_position(name)
            best = min(best, 1000.0 * float(np.linalg.norm(env.xyz - p)))
            lift = 1000.0 * (float(p[2]) - z0)
            if held(name) and lift > lift_mm:
                return {"ok": True, "detail": f"VLA lifted {name} {lift:.0f} mm after {steps} steps "
                                              f"({chunks} chunks of {horizon}, {policy.last_ms} ms each)",
                        "steps": steps, "chunks": chunks, "horizon": horizon, "prompt": prompt,
                        "lift_mm": round(lift, 1), "min_dist_mm": round(best, 1)}
            if steps >= budget:
                break
    return {"ok": False, "detail": f"VLA did not lift {name} in {steps} steps ({chunks} chunks of {horizon}, "
                                   f"closest {best:.0f} mm)",
            "steps": steps, "chunks": chunks, "horizon": horizon, "prompt": prompt, "lift_mm": round(lift, 1),
            "min_dist_mm": round(best, 1)}
