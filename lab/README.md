# lab: the demo loop

Everything that ran on the robot laptop in the brickd demo.

| Path | What |
|---|---|
| [`src/chain/`](src/chain) | The chain server: speech → plan → world → policy → arm, with its API. Start with [`src/chain/README.md`](src/chain/README.md). |
| [`src/orchestrator/`](src/orchestrator) | The Gemma planner: scene table, tools, and the closed loop with the inspection reports |
| [`src/perception/`](src/perception) | Top-camera detection and tracking, 3D brick fits and face textures, and the side-camera cut-out |
| [`src/sim/`](src/sim), [`configs/`](configs) | The MuJoCo twin of the bench |
| [`src/control/`](src/control) | Arm control, inverse kinematics and the policy runners |
| [`docs/`](docs) | Chain API, inspection station, top-down convention, a Gemma request example and benchmarks |
| [`tests/`](tests) | Tests that run without hardware |

## Run it

```bash
# on the robot laptop (arm and cameras connected); start Gemma first: scripts/gemma_server_intel.sh
python -m src.chain.server --rig sort --planner gemma --device xpu --sort-policy grabplus \
    --inspect-cls <station_inspection>/cls/best.pt --inspect-patchcore <station_inspection>/patchcore
```

To run the tests without hardware: `PYTHONPATH=. pytest -q tests/test_orchestrator.py tests/test_chain_*.py`.

The trained models are on [Hugging Face](https://huggingface.co/collections/peter-schaefer-robotics/team-brickd-intel-physical-ai-challenge-2026-6b1732a8521c428e95dc4e65).
