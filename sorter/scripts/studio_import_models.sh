#!/usr/bin/env bash
# Import LeRobot SmolVLA checkpoints from ~/so101-models into Physical AI Studio on the robot laptop.
#
#   ~/studio_import_models.sh peter_smolvla_pathA_filtered_step4000 [more folders ...]
#
# For each folder: copy it into Studio's container, convert it there with studio_import_smolvla.py (Studio's own
# SmolVLA, checked against LeRobot on a real frame pair, model.ckpt + torch export) and register it with
# `physicalai-studio models import-dir`; the Studio name is the folder name without "peter_". CPU only, no restart of
# Studio, no arm or camera. Simulation-trained checkpoints (hand camera only, joints in radians) are refused.
set -euo pipefail
C=physical-ai-studio-xpu
HERE=$(cd "$(dirname "$0")" && pwd)
docker exec "$C" mkdir -p /tmp/studio_import
for src in "$@"; do
    name=${src#peter_}
    echo "== $src -> $name"
    docker cp "$HOME/so101-models/$src" "$C:/tmp/studio_import/$src"
    if docker exec -i -w /app/application/backend "$C" nice -n 10 .venv/bin/python - "/tmp/studio_import/$src" "$name" --register \
        < "$HERE/studio_import_smolvla.py" 2>&1 | grep -v -i -E "warn|deprecat|Loading weights|^\s*$"; then
        echo "== $name imported"
    else
        echo "== $name NOT imported"
    fi
    docker exec "$C" rm -rf "/tmp/studio_import/$src" "/tmp/studio_import/out/$name"
done
