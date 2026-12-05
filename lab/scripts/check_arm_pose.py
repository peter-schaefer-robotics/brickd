"""Abort (or wait) until leader and follower poses match, before teleop recording.

On the first teleop step the follower snaps to the leader's pose. For the heavy
links that is a hard, fast motion, so they get a tight tolerance. The wrist and
gripper carry almost no inertia, so they get a loose one -- otherwise the gate
blocks on a harmless 30-unit wrist rotation.

Usage:
    check_arm_pose.py [follower_port] [leader_port] [max_delta] [timeout_s] [--wait]

Exit 0 = safe to start, exit 1 = still misaligned.
"""

import sys
import time

from lerobot.robots.so_follower import SO101FollowerConfig, SOFollower
from lerobot.teleoperators.so_leader import SO101LeaderConfig, SOLeader

args = [a for a in sys.argv[1:] if not a.startswith("--")]
WAIT = "--wait" in sys.argv
FOLLOWER_PORT = args[0] if len(args) > 0 else "/dev/ttyACM1"
LEADER_PORT = args[1] if len(args) > 1 else "/dev/ttyACM0"
MAX_DELTA = float(args[2]) if len(args) > 2 else 15.0  # normalized units, heavy links
TIMEOUT_S = float(args[3]) if len(args) > 3 else 300.0

# Multipliers on MAX_DELTA. The wrist and gripper move little mass, so a larger
# mismatch there is not worth blocking the start for.
TOLERANCE_FACTOR = {
    "shoulder_pan": 1.0,
    "shoulder_lift": 1.0,
    "elbow_flex": 1.0,
    "wrist_flex": 3.0,
    "wrist_roll": 4.0,
    "gripper": 3.0,
}

follower = SOFollower(SO101FollowerConfig(port=FOLLOWER_PORT, id="follower_arm"))
leader = SOLeader(SO101LeaderConfig(port=LEADER_PORT, id="leader_arm"))

follower.connect(calibrate=False)
leader.connect(calibrate=False)


def limit(joint: str) -> float:
    return MAX_DELTA * TOLERANCE_FACTOR.get(joint, 1.0)


def read_state() -> dict[str, tuple[float, float, float]]:
    """joint -> (leader, follower, |delta|)"""
    obs = follower.get_observation()
    lead = leader.get_action()
    out = {}
    for key, lead_val in lead.items():
        joint = key.removesuffix(".pos")
        follow_val = obs.get(f"{joint}.pos")
        if follow_val is not None:
            out[joint] = (lead_val, follow_val, abs(lead_val - follow_val))
    return out


try:
    deadline = time.monotonic() + TIMEOUT_S
    while True:
        state = read_state()
        over = {j: v for j, v in state.items() if v[2] > limit(j)}
        if not over:
            worst = max((v[2] / limit(j) for j, v in state.items()), default=0.0)
            print(f"\nOK: Arme sind nah genug beieinander ({worst * 100:.0f}% der Toleranz).")
            break
        if not WAIT:
            print(f"{'joint':<16}{'leader':>9}{'follower':>10}{'delta':>9}{'limit':>8}")
            for joint, (lv, fv, dv) in state.items():
                flag = "  <-- zu weit" if joint in over else ""
                print(f"{joint:<16}{lv:>9.1f}{fv:>10.1f}{dv:>9.1f}{limit(joint):>8.0f}{flag}")
            print(f"\nABBRUCH: {', '.join(over)} ausserhalb der Toleranz.")
            sys.exit(1)
        if time.monotonic() > deadline:
            print(f"\nTIMEOUT nach {TIMEOUT_S:.0f}s -- {', '.join(over)} immer noch zu weit.")
            sys.exit(1)
        off = " ".join(f"{j}:{v[2]:.0f}/{limit(j):.0f}" for j, v in over.items())
        print(f"\r  Leader an Follower angleichen -> {off}          ", end="", flush=True)
        time.sleep(0.5)
finally:
    follower.disconnect()
    leader.disconnect()
