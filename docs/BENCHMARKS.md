# Benchmarks on the robot laptop

HP OmniBook Ultra 14, Intel Core Ultra X9 388H (Panther Lake), Arc B390 iGPU, NPU 5 (50 TOPS), 61 GB RAM, OpenVINO 2026.5.

## Measured 5 December (CPU limited to 4 threads, network time only)

| Model | Device | Median | p90 |
|---|---|---|---|
| YOLO11n-seg brick detector, 1×3×640×640 | CPU | 39.1 ms | 48.7 ms |
| same | **NPU** | **2.24 ms** | 3.07 ms |
| PatchCore, 1×3×256×256 (batch fixed to 1 for the NPU) | CPU | 96.3 ms | 122.5 ms |
| same | **NPU** | **33.1 ms** | 33.5 ms |

The detector gives the same detections on the CPU and the NPU (same 52 anchors above 0.3, largest box difference 0.22 px).

SmolVLA s4 as an OpenVINO IR (FP16 weights, 10 flow steps unrolled, flow noise as an input so the output is deterministic): its maximum difference from PyTorch is 0.011 on normalised actions.

## Full table (`lab/scripts/intel_bench.py`)

Run 2026-12-06 00:57 on mains power, arm idle, Gemma's llama.cpp server loaded but idle. Power from RAPL (package-0 = the SoC, psys = the whole platform), averaged over each row; 15 s per row. Errors are max abs differences on normalised actions against PyTorch CPU f32 with the same inputs and the same flow noise.


Idle: {'psys_W': 13.3, 'package-0_W': 6.31, 'temp_C_max': 96.0}

## s4 SmolVLA grasp policy (one chunk = 50 actions, 20 executed at 30 Hz = 667 ms budget)

| runtime | device | precision | median_ms | p90_ms | err_vs_torch_f32 | err_vs_ov_cpu_f32 | parity_ok | package-0_W | psys_W | battery_W | mJ_per_inference | temp_C_max | compile_s | note | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PyTorch | CPU | f32 (reference) | 859.99 | 1564.32 |  |  |  | 39.65 | 57.88 |  | 34098.6 | 89.0 |  |  |  |
| PyTorch (deployed today) | GPU (XPU) | bf16 autocast | 142.65 | 196.26 | 0.023 |  |  | 38.58 | 57.4 |  | 5503.4 | 97.0 |  |  |  |
| OpenVINO | CPU | f32 | 951.49 | 961.77 | 0.0159 | 0.0 | True | 34.0 | 51.91 |  | 32350.7 | 98.0 | 7.5 |  |  |
| OpenVINO | GPU | f32 | 119.05 | 127.76 | 0.0018 | 0.0164 | True | 38.01 | 59.36 |  | 4525.1 | 82.0 | 8.3 |  |  |
| OpenVINO | GPU | f16 | 51.11 | 51.34 | 0.0044 | 0.0162 | True | 38.39 | 59.11 |  | 1962.1 | 92.0 | 8.9 | known-bad mode on Panther Lake (openvino#40374): not for deployment |  |
| OpenVINO | NPU | f16 |  |  |  |  |  |  |  |  |  |  |  |  | ult: ZE_RESULT_ERROR_INVALID_ARGUMENT, code 0x78000004 - generic error code for invalid arguments . [NPU_DRV] Driver reports a failure from vclAllocatedExecutableCreate4, return code: 2013265924 [NPU_VCL] Compiler returned msg: nGraph Bucketize output_type attribute 'si64' should have only SI32 type |

## Perception and inspection models

| model | device | input | median_ms | p90_ms | package-0_W | psys_W | battery_W | mJ_per_inference | temp_C_max | compile_s | error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| detector | CPU | 1x3x640x640 | 20.75 | 23.83 | 34.82 | 54.85 |  | 722.5 | 89.0 | 0.22 |  |
| detector | GPU | 1x3x640x640 | 2.05 | 2.14 | 30.87 | 50.23 |  | 63.3 | 97.0 | 0.88 |  |
| detector | NPU | 1x3x640x640 | 2.08 | 2.4 | 23.53 | 42.21 |  | 48.9 | 97.0 | 1.21 |  |
| patchcore | CPU | 1x3x256x256 | 48.5 | 54.61 | 31.97 | 51.53 |  | 1550.5 | 90.0 | 0.21 |  |
| patchcore | GPU | 1x3x256x256 | 3.08 | 3.17 | 31.99 | 51.1 |  | 98.5 | 79.0 | 0.99 |  |
| patchcore | NPU | 1x3x256x256 | 32.75 | 33.09 | 14.68 | 30.66 |  | 480.8 | 92.0 | 2.87 |  |

## Contention: policy on the iGPU while the detector runs at 30 Hz

| policy | detector_on | median_ms | p90_ms | detector_median_ms | package-0_W | psys_W | battery_W | temp_C_max | error |
|---|---|---|---|---|---|---|---|---|---|
| OpenVINO GPU f32 | NPU | 119.86 | 121.45 | 4.59 | 39.76 | 60.9 |  | 88.0 |  |
| OpenVINO GPU f32 | GPU | 125.01 | 130.27 | 62.38 | 39.84 | 61.32 |  | 98.0 |  |
| OpenVINO GPU f32 | CPU | 155.37 | 158.45 | 36.51 | 31.6 | 51.74 |  | 78.0 |  |


## Parity on 24 real wrist frames (2026-12-06 01:02)

| Runtime | Device | Max error vs PyTorch f32 | Median ms |
|---|---|---|---|
| PyTorch bf16 (before) | GPU (XPU) | 0.031 | 176 |
| OpenVINO f32 | GPU | 0.0022 | 125 |
| **OpenVINO f16 (deployed)** | GPU | **0.0070** | **54** |
| OpenVINO f32 | CPU | 1.86 (wrong on some frames: never use) | 930 |

The known GPU f16 problem for SmolVLA on Panther Lake (openvino issue 40374) does not show up for s4. OpenVINO's CPU plugin is the outlier.

In the grasp script itself, with pre- and post-processing included, on one real frame, 6 chunks each: PyTorch XPU 117–124 ms per chunk (first chunk 1.7 s, load 4 s); OpenVINO GPU f16 51 ms (first chunk 64 ms, load 0.8 s). The first and 20th actions agree within the run-to-run spread of the flow sampling (about 1–2 units on the arm's −100…100 scale).


## One-step distillation (SnapFlow, Intel Physical AI Studio), 2026-12-06

| Variant of s4 | Mean error vs 10-step, all 118 frames | Mean error, 22 real frames | Sim grasps (24 single-brick trials) |
|---|---|---|---|
| 10 flow steps (deployed) | – | – | 16/24 |
| SnapFlow student, 1 step (3000 training steps) | 0.083 | 0.141 | 19/24 |
| 1 step, no training | 0.073 | 0.134 | 16/24 |
| 2 steps, no training | 0.034 | 0.067 | 18/24 |

Robot-laptop latency of the 1- and 2-step variants: not measured yet. Full write-up: `experiments/2026-12-06-snapflow-s4.md`.

## Gemma 4 E4B planner: llama.cpp Vulkan vs OpenVINO Model Server, both on the iGPU (2026-12-06 11:37–11:45)

Same model size class (INT4 vs Q4_0), same laptop, arm idle, no other accelerator job running. OpenVINO: `OpenVINO/gemma-4-E4B-it-int4-ov` on OpenVINO Model Server 2026.5 (Docker, `--target_device GPU --tool_parser gemma4`), loads in 17 s. llama.cpp: b13004 Vulkan, Gemma 4 E4B Q4_0 + mmproj.

| | llama.cpp Vulkan | OpenVINO Model Server |
|---|---|---|
| Real planner (`lab/scripts/gemma_backend_bench.py`: tools + overhead image, 3 instructions × 2): valid plans | 6/6 | 6/6, same commands |
| Median seconds per plan | 9.9 | **8.2** |
| Decode, 3 × 200 tokens (`gemma_micro.py`, `gemma_energy.py`, two runs) | 20.0–21.6 tok/s | **22.3–23.9 tok/s** |
| Prefill, 2,639-token prompt, no prefix cache | 1,668 tok/s | **1,901 tok/s** |
| Package energy per token (two runs, order swapped) | 1.63 / 1.26 J | 1.29 / 1.42 J (no clear difference) |

OpenVINO is about 10 % faster at decoding and 14 % faster at prefill. Quirks seen with OpenVINO Model Server: after a tool result the model often returns an empty turn, so the planner sends its "respond with a tool call" nudge (costs ~0.4 s, more calls per plan: 4.2 vs 2.5); `<eos>` is left in the content next to tool calls; once the model asked a question in text before calling a tool. All plans still validated.

**Decision:** the demo keeps llama.cpp. The OpenVINO backend works and is a little faster, but the switch would come hours before judging, with an INT4 build Intel marks experimental and turn quirks the live chain has never seen. Full write-up: [`experiments/2026-12-06-gemma-openvino-vs-llamacpp.md`](experiments/2026-12-06-gemma-openvino-vs-llamacpp.md).
