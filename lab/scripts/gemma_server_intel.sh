#!/usr/bin/env bash
# Start / stop / check the Gemma 4 E4B orchestrator server on the Intel laptop (llama.cpp Vulkan on the Arc B390).
# Run from the owner's machine:  bash so101-lab/scripts/gemma_server_intel.sh start|stop|status|logs
# OpenAI-compatible endpoint afterwards: http://<robot-laptop-ip>:18790/v1 (Tailscale), model alias gemma-4-E4B-it.
# Files on the laptop: ~/so101-gemma/models/{gemma-4-E4B-it-Q4_0.gguf,mmproj-gemma-4-E4B-it-Q8_0.gguf}
#                      ~/so101-gemma/llama.cpp/llama-b13004 (llama.cpp release b13004, ubuntu-vulkan-x64)
set -euo pipefail
HOST=${GEMMA_HOST:-intel@intelhack-robot}
BIND=${GEMMA_BIND:-<robot-laptop-ip>}
PORT=${GEMMA_PORT:-18790}
CTX=${GEMMA_CTX:-16384}
MEM=${GEMMA_MEM:-16G}   # the iGPU shares system RAM; the VLA playground once froze this laptop, so cap it
UNIT=so101-gemma

remote() { timeout "${TIMEOUT:-40}" ssh -o BatchMode=yes "$HOST" "$@"; }

case "${1:-status}" in
  start)
    remote "systemctl --user is-active --quiet $UNIT && { echo already running; exit 0; }
      systemctl --user reset-failed $UNIT 2>/dev/null || true
      cd ~/so101-gemma/llama.cpp/llama-b13004 &&
      systemd-run --user --unit=$UNIT -p MemoryMax=$MEM -p MemorySwapMax=0 --working-directory=\$PWD \
        env LD_LIBRARY_PATH=\$PWD ./llama-server \
          -m \$HOME/so101-gemma/models/gemma-4-E4B-it-Q4_0.gguf \
          --mmproj \$HOME/so101-gemma/models/mmproj-gemma-4-E4B-it-Q8_0.gguf \
          --jinja -ngl 99 -c $CTX --alias gemma-4-E4B-it --host $BIND --port $PORT"
    echo "waiting for http://$BIND:$PORT/health ..."
    for _ in $(seq 1 30); do
      if curl -sf -m 3 "http://$BIND:$PORT/health" >/dev/null; then echo ready; exit 0; fi
      sleep 4
    done
    echo "not healthy after 120 s; see: $0 logs" >&2; exit 1 ;;
  stop)   remote "systemctl --user stop $UNIT; systemctl --user is-active $UNIT || true" ;;
  status) remote "systemctl --user is-active $UNIT || true; free -g | head -2"; curl -s -m 3 "http://$BIND:$PORT/health" || true; echo ;;
  logs)   remote "journalctl --user -u $UNIT --no-pager -n ${N:-60}" ;;
  *) echo "usage: $0 start|stop|status|logs" >&2; exit 2 ;;
esac
