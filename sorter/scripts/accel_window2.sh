#!/usr/bin/env bash
# Second accelerator window (~8 min, nothing else on the iGPU, CPU idle): which GRAB+ IR variant is right in GPU f16,
# then the clean latency table. On the robot laptop:  bash ~/so101-accel/accel_window2.sh
#   1. ov_f16_probe.py run: every GRAB+ variant in GPU f16 against PyTorch f32 (ref made on the CPU), plus base in f32
#   2. accel_bench.py: all loop models on CPU / iGPU / NPU (+ PyTorch XPU), the live page switched to it
# It refuses while the arm, a camera, the chain or the policy comparison is running, and while the iGPU is busy.
#   --wait: instead of refusing, wait (up to 60 min) until all of that has been quiet for 30 s, then run.
set -euo pipefail
cd "$(dirname "$0")"
PY=~/so101-vla-env/bin/python
busy() {  # arm/cameras, the known GPU users, and the iGPU itself as the live page measures it (compute engine > 5 %)
  fuser /dev/ttyACM* /dev/video* 2>&1 | grep -E '[0-9]' || true
  pgrep -af 'src\.chain\.server|policy_compare|pi05_server|gemma_backend_bench|gemma_micro|grasp_pi05|smolvla_grasp_test|studio_import' || true
  curl -s -m 3 http://127.0.0.1:18805/api/now | python3 -c 'import json,sys
try:
    g = json.load(sys.stdin)["gpu"]
    print("iGPU busy %.0f %%" % g["util"]) if g.get("util", 0) > 5 else None
except Exception:
    pass' || true
}
if [ "${1:-}" = "--wait" ]; then
  quiet=0
  for i in $(seq 360); do
    b=$(busy)
    if [ -z "$b" ]; then quiet=$((quiet + 1)); else quiet=0; [ $((i % 6)) -eq 1 ] && echo "$(date +%T) waiting: $(echo "$b" | head -2 | tr '\n' ' ' | cut -c1-160)"; fi
    [ $quiet -ge 3 ] && break
    sleep 10
  done
  [ $quiet -ge 3 ] || { echo "gave up after 60 min"; exit 1; }
  echo "$(date +%T) quiet for 30 s: starting"
fi
b=$(busy)
if [ -n "$b" ]; then echo "refusing: in use:"; echo "$b"; exit 1; fi
OUT=~/so101-accel/bench/$(date +%m%d_%H%M)_w2
mkdir -p "$OUT"
IR=~/so101-models/grabplus10k_ov/openvino_gpu_f16_wrong/model.xml

echo "== 1. f16 variants of the GRAB+ IR on the iGPU ($(date +%T))"
$PY -u ov_f16_probe.py run ~/so101-accel/f16probe/grabplus_ref.npz --device GPU --precisions f16 \
    --variant "base=$IR" --variant "nosdpa=$IR@GPU_ENABLE_SDPA_OPTIMIZATION=NO" \
    --variant "vlm_f32=$HOME/so101-accel/f16probe/vlm_f32.xml" --variant "attn_f32=$HOME/so101-accel/f16probe/attn_f32.xml" \
    --variant "bf16=$HOME/so101-models/grabplus10k_ov_bf16/openvino_untested/model.xml" \
    --variant "int8w=$HOME/so101-models/grabplus10k_ov_int8w/openvino_untested/model.xml" \
    --out "$OUT/f16_probe.json" 2>&1 | grep -E '^\{' | tee "$OUT/f16_probe.log"
$PY -u ov_f16_probe.py run ~/so101-accel/f16probe/grabplus_ref.npz --device GPU --precisions f32 --variant "base=$IR" \
    --out "$OUT/f32_probe.json" 2>&1 | grep -E '^\{' | tee -a "$OUT/f16_probe.log"

echo "== 2. clean latency table ($(date +%T))"
$PY -u accel_bench.py --out "$OUT" --torch-xpu --throughput --ir "grabplus=$IR" \
    --ir "grabplus_int8w=$HOME/so101-models/grabplus10k_ov_int8w/openvino_untested/model.xml" 2>&1 | tail -32
ln -sfn "$OUT" ~/so101-accel/bench/latest_w2
echo "done $(date +%T): $OUT (the live page still shows bench/latest; switch it after checking the numbers)"
