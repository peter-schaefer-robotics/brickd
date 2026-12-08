# sorter: training the grasp policy and the tools for the real arm

| Path | What |
|---|---|
| [`src/sim/`](src/sim), [`src/data/`](src/data), [`configs/`](configs) | Randomised MuJoCo scenes and the scripted teacher demos the grasp policy learned from |
| [`src/sorter/`](src/sorter) | The sort pipeline, policy training and evaluation on Modal, and the OpenVINO export (`modal_export.py`) |
| [`scripts/`](scripts) | Tools for the real arm: grasp tests, the IK teacher, station capture and accelerator benchmarks |
| [`DECISIONS.md`](DECISIONS.md) | What we decided and why |
| [`BENCHMARK_2026-12-06_HIL.md`](BENCHMARK_2026-12-06_HIL.md) | Grasp benchmark on the real arm |
| [`ACCELERATORS.md`](ACCELERATORS.md) | Which model runs on which chip of the laptop (in German) |
| [`IK_TEACHER.md`](IK_TEACHER.md), [`STATION_CAPTURE.md`](STATION_CAPTURE.md) | The IK teacher and the station capture (in German) |
| [`TOP_CAMERA_CALIBRATION.md`](TOP_CAMERA_CALIBRATION.md), [`STUDIO_MODELS.md`](STUDIO_MODELS.md) | Top-camera calibration, and our models in Intel Physical AI Studio |

The trained policies are on Hugging Face:
- [brickd s4](https://huggingface.co/peter-schaefer-robotics/brickd-s4-sim2real), trained in simulation only;
- [GRAB+](https://huggingface.co/peter-schaefer-robotics/brickd-grabplus), the policy that ran in the demo.
