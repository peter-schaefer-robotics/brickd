# Decisions

What we decided and why, sorted by area. State of 5 Dec 2026.

## Strategy

| Decision | Why |
|---|---|
| Two paths: **A** our modular pipeline as the baseline, **B** a VLA end to end | A works in simulation; B is the end-to-end direction. A is the fallback if B does not get there |
| Record once in Studio, use the demos for both paths | One recording day; path A cuts out only the last centimetres (grasp, release) |
| Simulation first, then the real rig | Cheap comparison of the VLAs before using real demos and GPU time |
| Duplo only, no LEGO training | Simulation, grasp height and detector are built for Duplo |
| Side quests only after A or B runs end to end | Time |

## Hardware and layout

| Decision | Why |
|---|---|
| Layout as in the simulation, robot-base frame (x forward, y left): bricks in x 16–30 cm, y ±4 cm; bowl "good" at (23, +16.5), "reject" at (27, −16.5), "circle" at (39.5, 0) | Our models and the sim demos assume it; the real layout matches within about 1 cm |
| Real bowl colours: green = good, blue = reject, pink = circle | What is on the table; prompts use the real colours |
| **The measured top camera pose is the reference** (since 5 Dec): 44 cm forward, 45 cm right, 88 cm high, looking across the table 53° down (`configs/sim_env.yaml`) | Camera placed as the rig allows; the simulation follows the rig instead of the other way round |
| Top camera D415 at USB 3-2.3, station D415 at USB 3-3.3, wrist camera Innomaker | As connected now; re-check after any replug |
| Station camera: RGB only, no depth | Anomalib needs colour only; depth would switch on the IR projector, which shines into the top camera |
| D415s on USB 3 | On USB 2 the streams tear and depth is limited |
| Mark the camera stands; do not move them after calibration | Calibration and the saved reference images stay valid |

## Studio and recording

| Decision | Why |
|---|---|
| Physical AI Studio for environment, recording and VLA fine-tuning | Mandatory at the challenge |
| Camera names exactly `top` and `wrist`, 640x480 at 30 fps | Same keys as our sim data, so both can be mixed |
| Station D415 not in the VLA environment | Only the inspection uses it |
| PICK episodes start at the park pose and end with the brick 4–5 cm up; PLACE episodes start at the station and end after release | Short, consistent episodes |
| Prompts word for word: "pick up the {colour} {shape}", "put the brick in the {colour} bin" | Same as in the simulation |
| Restart the Studio container after any USB change; only one program uses a camera or arm port at a time (stop teleop and our tools first) | The container sees only devices present at its start; V4L2 and serial ports are exclusive |

## Models

| Decision | Why |
|---|---|
| Path A: SmolVLA grasp + IK + SmolVLA release (variant A), scripted grasp as fallback | Best simulation result; no ACT, no full VLA in path A |
| Path B: choose between SmolVLA, Pi0.5 and MolmoAct2 by the sim comparison | Language fidelity and success rate, not reputation |
| Target brick shown as a marker in the image plus a short prompt, language for "what" and "where to" | A few hundred demos do not teach reliable selection among several bricks by words alone |
| Main's production VLA not used | 0/14 picks in our loop in simulation |
| Inspection: Anomalib PatchCore, refitted on real station crops | Works in simulation; AnomalyDINO is a side quest |

## Orchestrator and language

| Decision | Why |
|---|---|
| v0 fixed logic first; then v1 TTS, v2 STT, v3 VLM | Each step adds one thing that can fail |
| The language model only writes commands in a fixed JSON format; the fixed logic checks them; it never moves the arm | Safety and predictable behaviour |
| STT: Parakeet; fallback Whisper via OpenVINO GenAI (runs on the NPU). TTS: Kokoro or Piper on the CPU. VLM: Gemma 4 E4B INT4 | Small enough for the laptop; export of Parakeet and Gemma 4 to OpenVINO is unverified |

## Accelerators

| Device | Runs |
|---|---|
| iGPU | VLA in FP16 with asynchronous chunks; Anomalib while the VLA pauses |
| NPU | YOLO INT8 all the time; STT and the orchestrator's LLM on events |
| CPU | Control loop, IK, tracker, TTS, orchestrator v0 |

## Compute, data and repository

| Decision | Why |
|---|---|
| Heavy compute (generation, training, evaluation) on Modal; the laptops stay light | The Mac is nearly full; the robot laptop runs the rig |
| Ask before any new Modal spending; the sim comparison is approved at about 20 $ | Budget |
| Every trained model to Hugging Face twice: `IntelHack` and a private personal copy | Nothing only on the team's accounts |
| The Hugging Face token stays in the Modal secret `huggingface`, handled by its owner only | Security |
| Work on `peter-dev`; never touch `main` or a colleague's branches; push only when asked; a private backup repo mirrors `peter-dev` | Shared repository |
| Real photos stay local, stripped of metadata before they go anywhere | Privacy |
| No AI attribution in commits or docs | Owner's rule |
