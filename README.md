# Team brickd: Winner of the Intel Physical AI Challenge 2026 in Zurich

🏆 **1st place and €5,000 prize**, awarded by Intel Robotics on 6 December 2026.

**Pick. Inspect. Place.** A robot cell that checks every part before it places it, steered by voice and running
entirely on one Intel Core Ultra laptop.

<p align="center">
  <a href="https://peter-schaefer-robotics.github.io/brickd/media/demo_inspect.mp4"><img src="assets/demo.gif" width="720" alt="The SO-101 arm grasps an orange Duplo brick and turns it in front of the inspection camera"></a>
  <br><sub>Real arm, real time: SmolVLA grasps the brick, then the arm turns it in front of the inspection camera.</sub>
</p>

<p align="center">
  <a href="https://peter-schaefer-robotics.github.io/brickd/media/demo_inspect.mp4">▶ Video: grasp and inspect</a> ·
  <a href="https://peter-schaefer-robotics.github.io/brickd/media/demo_sort.mp4">▶ Video: sorting</a> ·
  <a href="https://peter-schaefer-robotics.github.io/brickd/">Pitch deck</a> ·
  <a href="docs/brickd_report.pdf">Project report (PDF)</a> ·
  <a href="https://huggingface.co/collections/peter-schaefer-robotics/team-brickd-intel-physical-ai-challenge-2026-6b1732a8521c428e95dc4e65">Models on Hugging Face</a>
</p>

## What it does

Production lines pick, place and hope. brickd adds the missing step: every part is picked, **inspected**, and placed
according to its verdict.

An SO-101 arm sorts Duplo bricks onto plates. You say what you want ("sort by colour", "defects to the pink plate").
A local language model turns that into a plan, a camera finds every brick, and a vision-language-action policy that
learned to grasp **in simulation only** picks the brick up. The arm turns the brick in front of a side camera, an
anomaly detector and a mark classifier judge it, and inverse kinematics places it on the plate the verdict picked.

<p align="center"><img src="assets/pipeline.svg" width="900" alt="brickd pipeline: speech, plan, see, grasp, inspect, place"></p>

**Highlights**

- **Language in, closed loop out.** Gemma plans with tools (`choose_targets`, `submit_command_chain`). It gets every
  inspection report back, decides the drop-off itself and asks you when an order is unclear.
- **Defects caught before the grasp.** The top camera fits a 3D box to every brick and unwraps its visible faces into
  textures. If the mark classifier is already sure from above (≥ 0.9), the brick skips the inspection station.
- **The camera may move.** Every 3 s the top view is matched against a reference view (ORB homography), so a bumped
  camera is corrected on the fly: 16 px of drift became 0.3–0.5 px. After a hard knock, one call re-bases the camera
  live, without a restart.

## Results

**Simulation to real.** The grasp policy is a SmolVLA trained on 2,400 simulated episodes with randomised lighting,
backgrounds, bricks, bins, friction and mass, plus servo errors measured on the real arm. It runs on the real arm
without any real training data.

<p align="center"><img src="assets/twin_side_by_side.jpg" width="900" alt="Left: the real bench seen by the top camera, with the planned path. Right: the same scene in the MuJoCo twin, from the top, side and hand cameras"></p>

| | |
|---|---|
| Sort run on the real arm, simulation-only policy | 20 of 30 grasps held, **all 20 bricks on the right plate** |
| Grasps held inside the area the simulation covered | **82 %** (23 of 28) |
| Post-trained policy (GRAB+) across the whole table | 67 of 109 held, up to **12 in a row** |
| Simulated test grid, 108 scenes | **78 %** of grasps held after post-training (base policy 43 %) |
| 25 held-out simulated test scenes | 23 solved |

We compared five grasp policies in **hardware-in-the-loop benchmarks** on the real arm: simulation-trained SmolVLAs,
the post-trained GRAB+, and Pi0.5 fine-tuned on our own real demonstrations. Each run gets an automatic verdict.

**Inspection.** The arm shows each held brick to the side camera from 18 angles and stops early once a mark is seen
twice. PatchCore reaches an AUROC of 0.92 per brick. On held-out real bricks every one was classified right, and no
clean brick was flagged.

**Perception.** The brick detector is a YOLO11n-seg trained on 1,547 real frames that were labelled automatically, with
no hand labels. On a hand-checked test set from held-out episodes it reaches F1 0.97 (158 of 162 bricks found).

## Every chip has a job

Everything runs locally on an HP OmniBook Ultra 14 (Intel Core Ultra X9 388H). Each model sits on the chip that suits
it, through OpenVINO where it pays off.

| Stage | Model | Runs on | Latency |
|---|---|---|---|
| Brick masks | YOLO11n-seg | NPU, OpenVINO | 2.4 ms |
| Mark classifier | YOLO11n-cls | NPU, OpenVINO | 0.24 ms |
| Defect check | PatchCore (Anomalib) | Arc iGPU, OpenVINO f16 | 3.6 ms |
| Grasp and release | SmolVLA (GRAB+) | Arc iGPU, OpenVINO f16 | 89 ms per 50-action chunk (PyTorch: 191 ms) |
| Planning | Gemma 4 E4B | Arc iGPU, llama.cpp Vulkan | 7–10 s per plan |
| Speech to text | Parakeet TDT 0.6B | CPU | 0.34 s for 1.8 s of speech |

- With the policy on the iGPU, brick detection stays at **4.6 ms on the NPU**. It would take 62 ms if it shared the
  iGPU, too slow for 30 fps.
- OpenVINO is **up to 17×** faster than the CPU and **2.2×** faster than PyTorch on the same iGPU.
- During a live sort the chip draws **29 W** on average (43 W peak, 65 W limit).

Full numbers: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

## What we explored

- **Skills vs. end-to-end.** A VLA for the grasp and release only, with planning, detection and inverse kinematics
  around it, against VLAs that do the whole task. The skill split was more reliable and easier to verify, so the demo
  uses it.
- **More and harder simulation.** Adding 50 % more simulated grasps over a wider area doubled the simulated grasp rate
  (38 % → 75 %). Post-training on plates, bricks on their side and tight spots gave GRAB+.
- **Real demonstrations.** We recorded our own teleoperated demonstrations and fine-tuned SmolVLA and Pi0.5 on them.
- **LLM serving.** Gemma on OpenVINO Model Server was about 10 % faster than llama.cpp. The demo keeps llama.cpp for
  stability.

## Repository

| Folder | What |
|---|---|
| [`lab/`](lab) | The demo loop: chain server, Gemma orchestrator, perception and inspection, MuJoCo twin, arm control, calibration, tests |
| [`console/`](console) | The run console: voice or text in, the plan, every stage, cameras, twin and latencies |
| [`sorter/`](sorter) | Simulation data generation and training of the grasp policy, the real-arm sort worker, OpenVINO export, benchmarks |
| [`docs/`](docs) | Benchmarks, design decisions, selected experiments, the project report |
| [`env/`](env) | Nix flake and uv lock |

## Run it

```bash
# on the robot laptop (arm and cameras connected); start Gemma first: lab/scripts/gemma_server_intel.sh
cd lab && python -m src.chain.server --rig sort --planner gemma --device xpu --sort-policy grabplus \
    --inspect-cls <station_inspection>/cls/best.pt --inspect-patchcore <station_inspection>/patchcore
python3 console/serve.py --chain http://127.0.0.1:18800          # then open http://127.0.0.1:18801
```

Tests without hardware: `cd lab && PYTHONPATH=. pytest -q tests/test_orchestrator.py tests/test_chain_*.py`.

## Team

<p align="center"><img src="assets/team.jpg" width="600" alt="The four team members holding the first-place check of the Intel Physical AI Challenge"></p>

Bernhard Viertel · Julian Mörk · Peter Schaefer · Tomo Clement

## License

The code is released under the [MIT License](LICENSE). The models on [Hugging Face](https://huggingface.co/collections/peter-schaefer-robotics/team-brickd-intel-physical-ai-challenge-2026-6b1732a8521c428e95dc4e65) carry their own
licenses: Apache-2.0 for the SmolVLA policies, AGPL-3.0 for the YOLO models.
