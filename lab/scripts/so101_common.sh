#!/usr/bin/env bash
# Shared device constants and preflight for the SO-101 LeRobot scripts.
# Source this; do not execute it.

VENV=${VENV:-~/lerobot-env}

# Stable by-id paths; the follower/leader assignment comes from Physical AI Studio's DB.
FOLLOWER_PORT=${FOLLOWER_PORT:-/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C94084974-if00}
LEADER_PORT=${LEADER_PORT:-/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C94082140-if00}

# RealSense *device* serials from rs.context().query_devices() -- NOT the module
# serials that appear in /dev/v4l/by-id, which look similar but do not work here.
TOP_SERIAL=${TOP_SERIAL:-349222060289}   # overhead view
SIDE_SERIAL=${SIDE_SERIAL:-243722064945} # side view
HAND_PATH=${HAND_PATH:-/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-1080p-S1_SN0001-video-index0}

FPS=${FPS:-30}
WITH_SIDE=${WITH_SIDE:-1}   # 0 = skip the side camera (e.g. while Studio holds it)
TOP_DEPTH=${TOP_DEPTH:-1}
SIDE_DEPTH=${SIDE_DEPTH:-1}

# rerun's default gRPC port is 9876, but Physical AI Studio's docker-proxy already
# binds 127.0.0.1:9876. rr.spawn() therefore cannot host its viewer and the stream
# goes nowhere, so run our own viewer on a free port and point lerobot at it.
RERUN_PORT=${RERUN_PORT:-9877}

so101_preflight() {
    echo "== Preflight =="
    local port
    for port in "$FOLLOWER_PORT" "$LEADER_PORT"; do
        [[ -e $port ]] || { echo "FEHLT: $port"; return 1; }
    done
    echo "  Follower $(readlink -f "$FOLLOWER_PORT")  |  Leader $(readlink -f "$LEADER_PORT")"

    # Physical AI Studio's publisher opens a camera exclusively; LeRobot then cannot.
    if pgrep -f "_publisher_worker" >/dev/null 2>&1; then
        echo "  WARNUNG: Physical AI Studio streamt gerade -- Kamera-Ansicht dort schliessen."
    fi

    local found
    mapfile -t found < <("$VENV/bin/python" - <<'PY'
import pyrealsense2 as rs
for d in rs.context().query_devices():
    print(d.get_info(rs.camera_info.serial_number))
PY
)
    echo "  RealSense gefunden: ${found[*]:-keine}"
    local want
    for want in "$TOP_SERIAL" $([[ $WITH_SIDE == 1 ]] && echo "$SIDE_SERIAL"); do
        [[ " ${found[*]} " == *" $want "* ]] || { echo "FEHLT: RealSense $want"; return 1; }
    done
    [[ -e $HAND_PATH ]] || { echo "FEHLT: $HAND_PATH"; return 1; }
}

# Build the --robot.cameras value. Depth lands in the dataset as
# observation.images.{cam}_depth (HEVC Main12/gray12le, is_depth_map=true, mm).
so101_cams() {
    local top_depth side_depth cams
    top_depth=$([[ $TOP_DEPTH == 1 ]] && echo true || echo false)
    cams="{ hand: {type: opencv, index_or_path: $HAND_PATH, width: 640, height: 480, fps: $FPS}"
    cams+=", top: {type: intelrealsense, serial_number_or_name: $TOP_SERIAL, width: 640, height: 480, fps: $FPS, use_depth: $top_depth}"
    if [[ $WITH_SIDE == 1 ]]; then
        side_depth=$([[ $SIDE_DEPTH == 1 ]] && echo true || echo false)
        cams+=", side: {type: intelrealsense, serial_number_or_name: $SIDE_SERIAL, width: 640, height: 480, fps: $FPS, use_depth: $side_depth}"
    fi
    cams+=" }"
    printf '%s' "$cams"
}

# Start a rerun viewer on RERUN_PORT unless one is already listening there, and
# echo the lerobot flags that point at it.
so101_rerun_args() {
    if ! ss -ltn "sport = :$RERUN_PORT" 2>/dev/null | grep -q LISTEN; then
        echo "  rerun-Viewer startet auf Port $RERUN_PORT ..." >&2
        nohup "$VENV/bin/rerun" --port "$RERUN_PORT" >/tmp/rerun-viewer.log 2>&1 &
        local i
        for i in $(seq 40); do
            ss -ltn "sport = :$RERUN_PORT" 2>/dev/null | grep -q LISTEN && break
            sleep 0.25
        done
    fi
    printf -- '--display_ip=127.0.0.1 --display_port=%s' "$RERUN_PORT"
}

# Wait until leader and follower poses match, so teleop does not snap the arm.
so101_pose_gate() {
    local script_dir=$1 wait_s=${2:-300}
    echo
    echo "== Arm-Abgleich =="
    echo "  Leader-Arm in die Pose des Followers bringen -- es geht automatisch weiter."
    "$VENV/bin/python" "$script_dir/check_arm_pose.py" \
        "$FOLLOWER_PORT" "$LEADER_PORT" 15 "$wait_s" --wait
}
