#!/usr/bin/env bash
# Import LeRobot SmolVLA checkpoints from ~/so101-models into Physical AI Studio on the robot laptop.
#
#   ~/studio_import_models.sh peter_smolvla_pathA_filtered_step6000 grabplus_latest ...   # convert and register
#   CHECK_ONLY=1 ~/studio_import_models.sh s4low_latest                                   # convert and check only
#
# For each folder (symlinks resolved; the Studio name is the real folder name without "peter_", plus "_m100" for a
# simulation checkpoint whose units are folded): copy it and the follower calibration into Studio's container,
# convert it there with studio_import_smolvla.py (checked against LeRobot, model.ckpt + torch export) and register it
# with `physicalai-studio models import-dir`. CPU only, no restart of Studio, no arm or camera.
set -euo pipefail
C=physical-ai-studio-xpu
HERE=$(cd "$(dirname "$0")" && pwd)
CALIB=${CALIB:-$HOME/so101-lab/calibration/latest_follower_arm.json}
docker exec "$C" mkdir -p /tmp/studio_import
docker cp -L "$CALIB" "$C:/tmp/studio_import/calib.json"
for arg in "$@"; do
    src=$(basename "$(readlink -f "$HOME/so101-models/$arg")")
    name=${src#peter_}
    if grep -q '"observation.images.camera1"' "$HOME/so101-models/$src/config.json"; then :; else name="${name}_m100"; fi
    echo "== $arg ($src) -> $name"
    docker cp -L "$HOME/so101-models/$src" "$C:/tmp/studio_import/$src"
    flags=(--calib /tmp/studio_import/calib.json)
    [ -z "${CHECK_ONLY:-}" ] && flags+=(--register)
    if docker exec -i -w /app/application/backend "$C" nice -n 10 .venv/bin/python - "/tmp/studio_import/$src" "$name" \
        "${flags[@]}" < "$HERE/studio_import_smolvla.py" 2>&1 | grep -v -i -E "warn|deprecat|Loading weights|^\s*$"; then
        echo "== $name done"
    else
        echo "== $name NOT imported"
    fi
    docker exec "$C" rm -rf "/tmp/studio_import/$src" "/tmp/studio_import/out/$name"
done
