#!/usr/bin/env bash
# Start / stop / check the Gemma 4 E4B orchestrator server on the Intel laptop (llama.cpp Vulkan on the Arc B390).
# Run from the owner's machine:  bash so101-lab/scripts/gemma_server_intel.sh start|stop|status|logs
# OpenAI-compatible endpoint afterwards: http://<robot-laptop-ip>:18790/v1 (Tailscale), model alias gemma-4-E4B-it.
# Tuning (2026-12-05, measured with scripts/gemma_bench.py): the Arc B390 generates 30 tokens/s whatever the flags, so the
# server flags below are about correctness and the cache: one slot with the whole context (the default made 4 slots of
# 4096 tokens), flash attention, prompt-cache reuse, no thinking tokens. The speed-up comes from the request side
# (src/chain/gemma_client.py: forced tool calls, short reasoning, max_tokens, JPEG image, warm-up).
# Files on the laptop: ~/so101-gemma/models/{gemma-4-E4B-it-Q4_0.gguf,mmproj-gemma-4-E4B-it-Q8_0.gguf}
#                      ~/so101-gemma/llama.cpp/llama-b13004 (llama.cpp release b13004, ubuntu-vulkan-x64)
set -euo pipefail
HOST=${GEMMA_HOST:-intel@intelhack-robot}
BIND=${GEMMA_BIND:-<robot-laptop-ip>}
PORT=${GEMMA_PORT:-18790}
CTX=${GEMMA_CTX:-8192}     # one slot of 8192 tokens (a plan is ~2.7k prompt + <1k generated); was 16384 split over 4 auto slots
EXTRA=${GEMMA_EXTRA:--np 1 -fa on --cache-reuse 256 --reasoning-budget 0}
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
          --jinja -ngl 99 -c $CTX $EXTRA --alias gemma-4-E4B-it --host $BIND --port $PORT"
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
