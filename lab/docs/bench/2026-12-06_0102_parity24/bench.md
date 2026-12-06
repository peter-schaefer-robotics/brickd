# Intel bench 2026-12-06 01:02:03

Intel(R) Core(TM) Ultra X9 388H | OpenVINO 2026.5.0-23836-f36b4c17f38-releases/2026/5 | devices ['CPU', 'GPU', 'NPU'] | power source: RAPL package-0+psys | on AC: ['1']

Idle: {'package-0_W': 9.06, 'psys_W': 23.49, 'temp_C_max': 86.0}

## s4 SmolVLA grasp policy (one chunk = 50 actions, 20 executed at 30 Hz = 667 ms budget)

| runtime | device | precision | median_ms | p90_ms | err_vs_torch_f32 | err_vs_ov_cpu_f32 | parity_ok | package-0_W | psys_W | battery_W | mJ_per_inference | temp_C_max | compile_s | note | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PyTorch | CPU | f32 (reference) | 0.0 | 0.0 |  |  |  |  |  |  |  |  |  |  |  |
| PyTorch (deployed today) | GPU (XPU) | bf16 autocast | 175.61 | 185.21 | 0.0312 |  |  | 29.16 | 43.76 |  | 5120.8 | 81.0 |  |  |  |
| OpenVINO | CPU | f32 | 929.71 | 939.9 | 1.8605 | 0.0 | True | 29.95 | 48.36 |  | 27844.8 | 94.0 | 1.6 |  |  |
| OpenVINO | GPU | f32 | 125.25 | 174.79 | 0.0022 | 1.8619 | False | 29.85 | 50.49 |  | 3738.7 | 73.0 | 0.9 |  |  |
| OpenVINO | GPU | f16 | 54.4 | 54.67 | 0.007 | 1.8609 | False | 30.11 | 49.9 |  | 1638.0 | 72.0 | 0.8 | known-bad mode on Panther Lake (openvino#40374): not for deployment |  |

## Perception and inspection models


## Contention: policy on the iGPU while the detector runs at 30 Hz

