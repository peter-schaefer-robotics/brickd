#!/usr/bin/env bash
# Teleoperate the SO-101 with the rerun UI (all cameras, depth maps, joint values).
# Nothing is recorded -- this is the check before record_rgbd.sh.
#
#   ./teleop_rgbd.sh                 # mit Kameras + rerun-Fenster
#   WITH_CAMS=0 ./teleop_rgbd.sh     # nur Arme, kein UI (schnellster Start)
#   MAX_REL= ./teleop_rgbd.sh        # ohne Geschwindigkeitsbremse (volles Teleop-Gefuehl)

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=so101_common.sh
source "$SCRIPT_DIR/so101_common.sh"

WITH_CAMS=${WITH_CAMS:-1}
DISPLAY_DATA=${DISPLAY_DATA:-$([[ $WITH_CAMS == 1 ]] && echo true || echo false)}
# No pose gate by default: for teleop the step limiter below is the real protection,
# and waiting for a hand-aligned wrist just costs time. record_rgbd.sh keeps the gate,
# because there a jerk at the start lands in episode 1.
SKIP_POSE_CHECK=${SKIP_POSE_CHECK:-1}
POSE_WAIT_S=${POSE_WAIT_S:-600}
# Clips each step's motion relative to the current position (lerobot ensure_safe_goal_position).
# 5 units at 30 Hz = 150 units/s, so the follower walks to the leader pose in ~1 s
# instead of snapping. Empty string = no limit.
MAX_REL=${MAX_REL-5}
TELEOP_TIME_S=${TELEOP_TIME_S:-}

if [[ $WITH_CAMS == 1 ]]; then
    so101_preflight
else
    echo "== Preflight (ohne Kameras) =="
    for port in "$FOLLOWER_PORT" "$LEADER_PORT"; do
        [[ -e $port ]] || { echo "FEHLT: $port"; exit 1; }
    done
    echo "  Follower $(readlink -f "$FOLLOWER_PORT")  |  Leader $(readlink -f "$LEADER_PORT")"
fi

[[ $SKIP_POSE_CHECK == 1 ]] || so101_pose_gate "$SCRIPT_DIR" "$POSE_WAIT_S"

ARGS=(
    --robot.type=so101_follower
    --robot.port="$FOLLOWER_PORT"
    --robot.id=follower_arm
    --teleop.type=so101_leader
    --teleop.port="$LEADER_PORT"
    --teleop.id=leader_arm
    --fps="$FPS"
    --display_data="$DISPLAY_DATA"
)
[[ $WITH_CAMS == 1 ]] && ARGS+=(--robot.cameras="$(so101_cams)")
[[ -n $MAX_REL ]] && ARGS+=(--robot.max_relative_target="$MAX_REL")
[[ -n $TELEOP_TIME_S ]] && ARGS+=(--teleop_time_s="$TELEOP_TIME_S")
if [[ $DISPLAY_DATA == true ]]; then
    read -ra RERUN_ARGS <<< "$(so101_rerun_args)"
    ARGS+=("${RERUN_ARGS[@]}")
fi

echo
echo "== Teleop =="
echo "  Kameras : $([[ $WITH_CAMS == 1 ]] && echo "hand, top(+depth), side(+depth)" || echo "keine")"
echo "  UI      : $([[ $DISPLAY_DATA == true ]] && echo "rerun-Fenster" || echo "aus")"
echo "  Bremse  : ${MAX_REL:-aus} (max. Schritt pro Zyklus bei ${FPS} Hz)"
echo "  Stop    : Ctrl-C bzw. kill $$"
echo

# The leader prompts "ENTER to use the calibration file, 'c' to recalibrate" whenever
# the motors hold different calibration values than the file (Studio writes its own).
# Feed plain newlines so a non-interactive start keeps the file instead of dying on EOF.
exec "$VENV/bin/lerobot-teleoperate" "${ARGS[@]}" < <(printf '\n\n\n\n')
