# Intel bench 2026-12-06 00:57:51

Intel(R) Core(TM) Ultra X9 388H | OpenVINO 2026.5.0-23836-f36b4c17f38-releases/2026/5 | devices ['CPU', 'GPU', 'NPU'] | power source: RAPL package-0+psys | on AC: ['1']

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
