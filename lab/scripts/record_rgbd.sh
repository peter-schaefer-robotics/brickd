#!/usr/bin/env bash
# Record SO-101 teleop episodes with LeRobot, including metric depth from the RealSense D415s.
#
# Depth is stored natively by LeRobot 0.7.0 as observation.images.{cam}_depth
# (HEVC Main12, gray12le, lossless) with is_depth_map=true -- the same thing
# Physical AI Studio refuses to write (_UnsupportedDepthEncoderConfig).
#
# Override anything via env vars, e.g.:
#   EPISODES=30 EP_TIME=30 TASK="Pick the defective brick and place it in the red plate." ./record_rgbd.sh

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=so101_common.sh
source "$SCRIPT_DIR/so101_common.sh"

EPISODES=${EPISODES:-30}
EP_TIME=${EP_TIME:-30}
RESET_TIME=${RESET_TIME:-10}
TASK=${TASK:-"Pick up the Lego brick, inspect it, and place it in the matching plate."}
REPO_ID=${REPO_ID:-IntelHack/so101-rgbd-sort}
ROOT=${ROOT:-~/so101-data/rgbd_sort}
# Default off: the rerun viewer blocks the SDK sender once its channel fills
# ("Sender has been blocked for over 5 seconds"), which stalls the control loop.
# Measured: UI on = run died after 16 s with 0 episodes; UI off = 891/900 frames.
DISPLAY_DATA=${DISPLAY_DATA:-false}
# spd-say runs into a 5 s timeout per episode announcement on this machine.
PLAY_SOUNDS=${PLAY_SOUNDS:-false}
SKIP_POSE_CHECK=${SKIP_POSE_CHECK:-0}
POSE_WAIT_S=${POSE_WAIT_S:-600}
MAX_REL=${MAX_REL-}                  # leer = ohne Bremse, volles Teleop-Gefuehl
# LeRobot defaults this to false, which writes every frame of every stream as a PNG
# first. With 5 streams (2 of them 16-bit depth) that starves the control loop: a
# 30 s episode came out as 232 frames, i.e. ~8 Hz instead of 30. Streaming encoding
# feeds the video encoders directly instead.
STREAMING=${STREAMING:-true}
EXTRA_ARGS=${EXTRA_ARGS:-}

so101_preflight
[[ $SKIP_POSE_CHECK == 1 ]] || so101_pose_gate "$SCRIPT_DIR" "$POSE_WAIT_S"

CAMS=$(so101_cams)

echo
echo "== Aufnahme =="
echo "  Episoden : $EPISODES x ${EP_TIME}s (Reset ${RESET_TIME}s)"
echo "  Task     : $TASK"
echo "  Ziel     : $ROOT"
echo "  Kameras  : $CAMS"
echo
echo "  Steuerung: Pfeil rechts = Episode beenden | Pfeil links = verwerfen+neu | ESC = Stop"
echo

ARGS=(
    --robot.type=so101_follower
    --robot.port="$FOLLOWER_PORT"
    --robot.id=follower_arm
    --robot.cameras="$CAMS"
    --teleop.type=so101_leader
    --teleop.port="$LEADER_PORT"
    --teleop.id=leader_arm
    --dataset.repo_id="$REPO_ID"
    --dataset.root="$ROOT"
    --dataset.single_task="$TASK"
    --dataset.num_episodes="$EPISODES"
    --dataset.episode_time_s="$EP_TIME"
    --dataset.reset_time_s="$RESET_TIME"
    --dataset.fps="$FPS"
    --dataset.push_to_hub=false
    --dataset.streaming_encoding="$STREAMING"
    --display_data="$DISPLAY_DATA"
    --play_sounds="$PLAY_SOUNDS"
)
[[ -n $MAX_REL ]] && ARGS+=(--robot.max_relative_target="$MAX_REL")
if [[ $DISPLAY_DATA == true ]]; then
    read -ra RERUN_ARGS <<< "$(so101_rerun_args)"
    ARGS+=("${RERUN_ARGS[@]}")
fi

# See teleop_rgbd.sh: plain newlines answer the leader's calibration-file prompt.
# shellcheck disable=SC2086
exec "$VENV/bin/lerobot-record" "${ARGS[@]}" $EXTRA_ARGS < <(printf '\n\n\n\n')
