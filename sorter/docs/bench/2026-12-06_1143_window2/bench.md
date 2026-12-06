# Accelerator bench 2026-12-06 11:45:05

cpu: Intel(R) Core(TM) Ultra X9 388H | gpu: Intel(R) Graphics [0xb080] (iGPU) | npu: Intel(R) AI Boost | openvino: 2026.5.0-23836-f36b4c17f38-releases/2026/5 | devices: ['CPU', 'GPU', 'NPU'] | ac: ['1']

| model | runtime | device | precision | p50_ms | p95_ms | mean_ms | runs | throughput_fps | package_W | mJ_per_inference | compile_s | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SmolVLA GRAB+ grasp/release | OpenVINO | CPU | f32 | 1070.01 | 1084.73 | 1052.53 | 16 |  | 31.84 | 34069.1 | 2.45 |  |
| SmolVLA GRAB+ grasp/release | OpenVINO | GPU | f32 | 192.11 | 200.22 | 192.4 | 60 |  | 30.29 | 5819.0 | 1.82 |  |
| SmolVLA GRAB+ grasp/release | OpenVINO | GPU | f16 | 90.17 | 96.06 | 90.23 | 60 |  | 30.49 | 2749.3 | 1.46 |  |
| SmolVLA GRAB+ grasp/release | OpenVINO | NPU | f16 |  |  |  |  |  |  |  |  | eric error code for invalid arguments . [NPU_DRV] Driver reports a failure from vclAllocatedExecutableCreate4, return code: 2013265924 [NPU_VCL] Compiler returned msg: nGraph Bucketize output_type attribute 'si64' should have only SI32 type |
| SmolVLA GRAB+ grasp/release, INT8 weights | OpenVINO | GPU | f16 | 84.06 | 97.31 | 86.4 | 60 |  | 35.82 | 3011.0 | 1.24 |  |
| SmolVLA s4 grasp/release | OpenVINO | GPU | f16 | 76.88 | 79.96 | 76.37 | 60 |  | 31.22 | 2400.2 | 1.76 |  |
| YOLO11n-seg brick detector | OpenVINO | CPU | f32 | 24.75 | 27.15 | 24.84 | 323 | 42.9 | 29.64 | 733.6 | 0.19 |  |
| YOLO11n-seg brick detector | OpenVINO | GPU | f32 | 8.63 | 11.85 | 8.64 | 926 | 303.3 | 22.52 | 194.3 | 0.28 |  |
| YOLO11n-seg brick detector | OpenVINO | GPU | f16 | 2.62 | 8.34 | 3.7 | 2000 | 341.6 | 23.44 | 61.4 | 0.04 |  |
| YOLO11n-seg brick detector | OpenVINO | NPU | f16 | 2.38 | 2.73 | 2.42 | 2000 | 654.3 | 30.54 | 72.7 | 0.03 |  |
| YOLO11n-cls mark classifier | OpenVINO | CPU | f32 | 2.24 | 2.85 | 2.23 | 2000 | 1164.8 | 32.29 | 72.3 | 0.05 |  |
| YOLO11n-cls mark classifier | OpenVINO | GPU | f32 | 0.47 | 2.51 | 0.68 | 2000 | 6765.4 | 28.55 | 13.4 | 0.1 |  |
| YOLO11n-cls mark classifier | OpenVINO | GPU | f16 | 0.28 | 0.51 | 0.4 | 2000 | 6996.7 | 34.27 | 9.6 | 0.02 |  |
| YOLO11n-cls mark classifier | OpenVINO | NPU | f16 | 0.24 | 0.44 | 0.28 | 2000 | 11357.6 | 24.16 | 5.8 | 0.01 |  |
| PatchCore anomaly (v2 masked) | OpenVINO | CPU | f32 | 60.78 | 69.1 | 59.67 | 135 | 17.1 | 26.98 | 1639.8 | 0.22 |  |
| PatchCore anomaly (v2 masked) | OpenVINO | GPU | f32 | 17.38 | 26.98 | 17.95 | 446 | 178.3 | 22.01 | 382.5 | 0.32 |  |
| PatchCore anomaly (v2 masked) | OpenVINO | GPU | f16 | 3.56 | 10.66 | 4.98 | 1606 | 224.2 | 25.81 | 91.9 | 0.06 |  |
| PatchCore anomaly (v2 masked) | OpenVINO | NPU | f16 | 24.19 | 25.08 | 24.37 | 329 | 43.3 | 23.49 | 568.2 | 0.09 |  |
| SmolVLA GRAB+ grasp/release | PyTorch | GPU (XPU) | bf16 autocast | 190.84 | 233.49 | 200.32 | 60 |  | 34.69 | 6620.2 |  |  |

## Deployed

| model | device | precision | p50 ms | p95 ms | vs CPU | before |
|---|---|---|---|---|---|---|
| SmolVLA GRAB+ grasp/release | GPU | OpenVINO F32 | 192.11 | 200.22 | 6x | PyTorch XPU bf16 191 ms |
| SmolVLA s4 grasp/release | GPU | OpenVINO FP16 | 76.88 | 79.96 |  |  |
| YOLO11n-seg brick detector | NPU | OpenVINO FP16 | 2.38 | 2.73 | 10x |  |
| YOLO11n-cls mark classifier | NPU | OpenVINO FP16 | 0.24 | 0.44 | 9x |  |
| PatchCore anomaly (v2 masked) | GPU | OpenVINO FP16 | 3.56 | 10.66 | 17x |  |
| Parakeet TDT 0.6B v3 speech | CPU | ONNX |  |  |  |  |
