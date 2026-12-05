"""Sim radians <-> LeRobot SO-101 joint units.

Our MJCF is so101_new_calib, so new-LeRobot degrees = rad2deg(q).
- "m100": LeRobot RANGE_M100_100 body joints with the hackathon follower calibration (what Physical AI Studio records).
- "old_deg": pre-PR#777 SO-100 degrees (MolmoAct2 SO100_101 mixture): lift_old = 90 - lift, elbow_old = elbow + 90.
- "deg": new-LeRobot degrees (use_degrees=True).
The gripper is 0 (closed) .. 100 (open), linear over the sim gripper range, in every convention.
"""
import numpy as np

# Hackathon follower calibration (~/Desktop/physical-ai-hackathon-zurich/configs/calibration/follower_arm.json).
CAL_MIN = np.array([744, 816, 854, 825, 0], float)
CAL_MAX = np.array([3470, 3200, 3044, 3160, 4095], float)
GRIP_LO, GRIP_HI = np.rad2deg(-0.17453), np.rad2deg(1.74533)


def to_model(q, conv, signs=None):
    signs = np.ones(6) if signs is None else np.asarray(signs, float)
    deg = np.rad2deg(np.asarray(q, float)) * signs
    grip = (deg[5] - GRIP_LO) / (GRIP_HI - GRIP_LO) * 100
    body = deg[:5].copy()
    if conv == "m100":
        ticks = body * 4096 / 360 + 2047
        body = (ticks - CAL_MIN) / (CAL_MAX - CAL_MIN) * 200 - 100
    elif conv == "old_deg":
        body[1] = 90 - body[1]
        body[2] = body[2] + 90
    return np.append(body, grip).astype(np.float32)


def to_sim(a, conv, signs=None):
    signs = np.ones(6) if signs is None else np.asarray(signs, float)
    a = np.asarray(a, float)
    body = a[..., :5].copy()
    if conv == "m100":
        ticks = (body + 100) / 200 * (CAL_MAX - CAL_MIN) + CAL_MIN
        body = (ticks - 2047) * 360 / 4096
    elif conv == "old_deg":
        body[..., 1] = 90 - body[..., 1]
        body[..., 2] = body[..., 2] - 90
    grip = a[..., 5:6] / 100 * (GRIP_HI - GRIP_LO) + GRIP_LO
    return np.deg2rad(np.concatenate([body, grip], -1) * signs)


