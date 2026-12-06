# brickd

A talking brick sorter: an SO-101 arm sorts and inspects Duplo bricks. Every model runs locally on the robot's
laptop, an Intel Core Ultra X9 388H with CPU, Arc B390 iGPU and NPU. The cloud was used only to generate data and
to train.

Intel Physical AI Challenge, Zurich, 4–6 December 2026.

## How it works

```
 mic / text ─► speech-to-text (Parakeet, CPU)
              │
              ▼
          Gemma 4 E4B (iGPU, llama.cpp Vulkan) ── writes a JSON plan of tool calls; it never moves the arm
              │
              ▼
          plan checker (fixed rules) ── rejects unknown bricks, unreachable plates, unsafe actions
              │
   top D415 ─► brick detector YOLO11n-seg (OpenVINO, NPU) ─► tracked world in robot coordinates
              │
              ▼
   wrist cam ─► SmolVLA grasp "GRAB+" (iGPU) ─► IK carry ─► inspection station (side D415, PatchCore + classifier)
              │                                                    │
              └──────── retry ladder / watchdog ◄──────────────────┴──► plate by label ─► release
```

The chain server ([`lab/src/chain`](lab/src/chain)) runs this loop. The console ([`console/`](console)) is the page
you talk to it through. It shows the plan, every stage, the cameras, the 3D twin and the latencies.

| Stage | Model | Runs on | Latency on the robot laptop |
|---|---|---|---|
| Brick detection | YOLO11n-seg, fine-tuned on 1,547 auto-labelled real frames (F1 0.97) | NPU, OpenVINO | 2.1 ms (CPU 21 ms) |
| Defect inspection | PatchCore (Anomalib) + YOLO classifier (circle / cross / clean) | iGPU, OpenVINO | PatchCore 3.1 ms (NPU 33 ms, CPU 48 ms) |
| Grasp | GRAB+: SmolVLA (~450 M) trained in simulation ("s4"), then post-trained | iGPU, OpenVINO f16 | 89 ms per 50-action chunk (PyTorch XPU: 191 ms) |
| Grasp (sim-only base) | SmolVLA s4, simulation data only | iGPU, OpenVINO f16 | 51 ms per chunk (PyTorch XPU: 143 ms) |
| Planning | Gemma 4 E4B, Q4 | iGPU, llama.cpp Vulkan | 7–10 s per plan, 30 tok/s |
| Speech | Parakeet TDT 0.6B v3 | CPU | |

Power, temperature and utilisation per device: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and the measurement window
of 6 Dec 11:43 in [`sorter/docs/bench/2026-12-06_1143_window2/bench.md`](sorter/docs/bench/2026-12-06_1143_window2/bench.md).
Why we built it this way: [`docs/DESIGN_DECISIONS.md`](docs/DESIGN_DECISIONS.md).

## Results

- **Sort run on the real arm** (s4 grasp, IK carry, release; 5 Dec 22:39–22:59): 20 of 30 grasps held, and **all 20
  bricks went into the right plate**. The policy was trained on simulated episodes only and ran zero-shot.
- **Grasp benchmark on the real arm** (6 Dec 12:05–12:19): GRAB+ held 3 of 3, including two bricks at x ≈ 33 cm,
  outside the simulation's training zone. The sim-only policies closed empty on the first brick. With 11 runs this
  is a small sample: [`sorter/BENCHMARK_2026-12-06_HIL.md`](sorter/BENCHMARK_2026-12-06_HIL.md).
- **More simulation data** (s4 + 50 % more grasps over a wider area, 108 trials in the twin): 81 held (75 %), against
  41 (38 %) for s4: [`sorter/SORTER.md`](sorter/SORTER.md).
- **Defect inspection** (PatchCore on 558 station views of 31 bricks): 11 of 14 defective bricks caught, 3 uncertain,
  no false alarm on 11 good bricks.
- **Accelerators**: moving the detector to the NPU leaves the iGPU to the policy. The detector takes 4.6 ms on the
  NPU while the policy runs, against 62 ms if both share the iGPU. Gemma on OpenVINO Model Server is ~10 % faster
  than llama.cpp; the demo keeps llama.cpp for stability:
  [`docs/experiments/2026-12-06-gemma-openvino-vs-llamacpp.md`](docs/experiments/2026-12-06-gemma-openvino-vs-llamacpp.md).
- All our SmolVLAs run in Intel Physical AI Studio as well: [`sorter/STUDIO_MODELS.md`](sorter/STUDIO_MODELS.md).

## Repository

| Folder | What |
|---|---|
| [`lab/`](lab) | The demo loop: chain server (`src/chain`), Gemma orchestrator (`src/orchestrator`), perception and inspection, the MuJoCo twin (`src/sim`), arm control, calibration, benchmarks, tests |
| [`console/`](console) | The run console: voice or text in, plan, stages, cameras, twin, latencies, stop |
| [`sorter/`](sorter) | Simulation data and training for s4 (`src/sorter`), the real-arm sort worker (`scripts/smolvla_grasp_test.py`, `scripts/sort_demo.sh`), the IK teacher, the station capture, OpenVINO export and the accelerator benchmarks |
| [`docs/`](docs) | Benchmarks, design decisions, selected experiments |
| [`env/`](env) | Nix flake and uv lock for the environment |

Models are on Hugging Face (private, available on request): `IntelHack/so101-sorter-policies` (s4 and its OpenVINO
IR), `IntelHack/so101-brick-seg-real` (detector), `IntelHack/so101-anomalib-inspection` (PatchCore and classifier).

## Run it

```bash
# the loop on the robot laptop (arm and cameras connected); Gemma first: lab/scripts/gemma_server_intel.sh
cd lab && python -m src.chain.server --rig sort --planner gemma --device xpu --sort-policy grabplus \
    --inspect-cls <station_inspection>/cls/best.pt --inspect-patchcore <station_inspection>/patchcore
python3 console/serve.py --chain http://127.0.0.1:18800          # http://127.0.0.1:18801

# the sort demo alone: s4 grasp, IK carry, release into the plate of the brick's colour
sorter/scripts/sort_demo.sh

# every model on CPU / GPU / NPU with power and temperature
python lab/scripts/intel_bench.py --help
```

Tests without hardware: `cd lab && PYTHONPATH=. pytest -q tests/test_orchestrator.py tests/test_chain_*.py`.

## Team

Julian Mörk, Tomo Clement, Bernhard Viertel, Peter Schaefer
