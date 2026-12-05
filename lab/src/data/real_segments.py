"""Automatic PICK / PLACE segmentation of real SO-101 'sort bricks' episodes (2026-12-05 NoDepth sessions).

Episode shape: rest -> reach + grasp -> lift -> carry to the inspection station and hold still (INSPECT, not trained)
-> carry to the bin -> release -> retreat. From the follower state only (RANGE_M100_100 joints + FK TCP):
  grasp/release : the gripper's holding plateau (src.sim.real_align.grasp_release_from_gripper)
  motion start  : first frame any joint moved > 1.5 units from the episode's first state
  lifted        : first frame after the grasp where the TCP is 35 mm above its grasp height
  place start   : last frame >= 85 % of the max xy distance from the release point (leaving the station)
PICK = [motion_start - 10, lifted + 10], PLACE = [place_start, release + 15]. Validated against the auto-label cuts of
NoDepth_1610 (see scripts/prep_real_session.py --validate).
"""
from __future__ import annotations

import numpy as np

from src.sim.real_align import grasp_release_from_gripper


def segment_episode(state_m100: np.ndarray, tcp_xyz: np.ndarray, fps: float = 30.0) -> dict | None:
    s = np.asarray(state_m100, dtype=np.float64)
    n = len(s)
    ev = grasp_release_from_gripper(s[:, 5])
    if ev is None:
        return None
    grasp, release = ev
    moved = np.where(np.abs(s[:, :5] - s[0, :5]).max(axis=1) > 1.5)[0]
    motion = int(moved[0]) if len(moved) else 0
    z = tcp_xyz[:, 2]
    up = np.where(z[grasp:release] > z[grasp] + 0.035)[0]
    lifted = int(grasp + up[0]) if len(up) else min(grasp + int(fps), release)
    # Leaving the station: last frame (between lifted and release) where the TCP is still >= 85 % of its maximum xy
    # distance from the release point. Validated on NoDepth_1610 (43 eps vs auto-label cuts): |err| median 13 frames,
    # 4/43 start > 1 s early (include some inspect motion), 13/43 > 1 s late (shorter PLACE). Prefer human/auto cuts
    # when a session has them.
    dd = np.linalg.norm(tcp_xyz[lifted:release, :2] - tcp_xyz[release, :2], axis=1)
    place_start = int(lifted + np.where(dd >= 0.85 * dd.max())[0][-1]) if len(dd) else lifted
    return {
        "motion_start": motion, "grasp": int(grasp), "lifted": lifted, "place_start": place_start,
        "release": int(release),
        "pick": [max(0, motion - 10), min(n - 1, lifted + 10)],
        "place": [place_start, min(n - 1, release + 15)],
    }
