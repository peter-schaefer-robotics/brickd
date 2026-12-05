# The chain page

One web page for the demo and for debugging: speech → plan → world → render → policy → watchdog → arm.

```bash
cd so101-lab
systemd-run --user --unit=so101-chain -p MemoryMax=4G -p MemorySwapMax=0 -p WorkingDirectory=$PWD \
  direnv exec . env PYTHONPATH=. SO101_SERVO_DR=real MUJOCO_GL=egl python -u -m src.chain.server --port 18800
# http://127.0.0.1:18800   (add --bind 0.0.0.0 for the LAN; --planner gemma --gemma-url http://<host>:18790/v1)
```

Open the page on the machine that serves it if you want the microphone: browsers allow it only on `localhost` or HTTPS.

## What is real and what is a stand-in (2026-12-05)

| Stage | Works today | Placeholder (shown greyed on the card, with what is missing) |
|---|---|---|
| Speech | typed text; browser speech API; **Parakeet TDT 0.6B v3** on the CPU (`speech.py`, needs `onnx-asr` beside the project) | — |
| Plan | keyword rules (`planner.py`, no model, never guesses); **Gemma 4 E4B** on the Intel laptop through `src/orchestrator` and `gemma_client.py` (7–10 s per plan); `auto` = rules when they are sure, Gemma otherwise | — |
| World | MuJoCo scene as a stand-in for reality (`SimRig.world()` emits the twin's message v1 plus `ext`) | `twin-live`: the so101-twin tracker, live |
| Render | the sim's cameras and the overhead ID image | `train-renderer`: `src/sim/twin_render.py` |
| Policy | scripted IK as a stand-in | `pi05`: the VLA on the rendered views |
| Watchdog | **real** (`watchdog.py`): retries, pick-only fallback, scripted IK, then asks the operator | — |
| Arm | MuJoCo arm | `real`: `twin_drive.py` |

## Rigs (`--rig`)

| rig | cameras | arm | policy default | use |
|---|---|---|---|---|
| `sim` | MuJoCo | MuJoCo | scripted IK stand-in | planner/watchdog demo, new scenes with 10 colours and all shapes |
| `replay` | a recorded real session (`--session`, `--episode`) | the recorded joints | the recorded actions | the whole real path on real images, no hardware |
| `mock` | one recorded real frame | software arm that follows every command, gripper blocks on the brick | real-arm IK teacher | IK teacher and VLAs end to end without hardware |
| `dry` | live D415 top/side + hand cam | read only | hold | check perception, policy inputs and chunk targets on the rig |
| `live` | live | **torque on with `--armed`** | hold | owner present; not run on hardware yet |

Real rigs: top view = training prep geometry (`configs/real_v3/calib.json`, z=0 warp), markers per mode (PICK crosshair,
PLACE circle, combined both), side = 4:3 crop + stateless YOLOE cutout, 14:12 calibration, joint-space move to the
recorded PICK/PLACE start pose before each policy run, chunk 50 / execute 25 at 30 Hz, slew and floor clamps.
Policy card: any LeRobot checkpoint under `~/so101-models` (split prompts if its `deploy_contract.json` has no
combined prompt, else combined), `ik-teacher`, `hold`, `replay`; switching loads in the worker. Watchdog ladder on a
real arm: policy, policy, IK teacher. The planner picture is the height-aware orthophoto (`perception.PlannerView`).

```bash
# Intel PC, Studio stopped, owner present (not run yet):
python -m src.chain.server --rig dry --planner gemma --bind 0.0.0.0 --detector-device npu --checkpoint <pretrained_model>
python -m src.chain.server --rig live --armed ...    # torque on
```

## Gemma

```bash
bash scripts/gemma_server_intel.sh start|stop|status|logs     # unit so101-gemma on the Intel laptop, http://<robot-laptop-ip>:18790/v1
python scripts/gemma_bench.py --label x --tool-choice required --terse --max-tokens 400   # timings per model turn
```

The page talks to it through `gemma_client.FastChat` (default URL above, changeable in the Debug card). Every model
turn is an event with wall time, generated tokens, tokens per second and cached prompt tokens. Switching the Plan
backend to `gemma` or `auto` warms the server's prompt cache. If the server does not answer, the page says so and
falls back to the keyword rules.

## Contract of a rig backend

`Chain` (in `server.py`) talks to one object, today `SimRig`. A real backend (twin live + `twin_drive`) implements the
same seven methods; nothing else in the page or the planner changes.

| Method | Returns | Used for |
|---|---|---|
| `world()` | twin message v1 (`twin/protocol.py`) + `ext: {gripper_open 0..1, age_s, tcp}`; bricks carry `color_name`, bins carry `role` | World inspector, IDs |
| `frames(highlight)` | `{name: RGB array}`: `overlay` (IDs), `top`, `wrist`, `inspect`; later also the three rendered policy views | the page |
| `obs(task, step)` | `watchdog.Obs`: gripper opening, `held`, lift in mm, distance to the goal | the watchdog, every control step |
| `attempt_pick(task, strategy, fault, budget)` | `{ok, detail}`; `strategy` is the ladder rung: `policy`, `pick_only`, `scripted_ik` | one pick attempt |
| `place(task)`, `investigate(...)` | `{ok, detail}`, inspection report | the rest of a task |
| `refresh(ids)`, `recover()` | — | update IDs after the scene changed; open, lift, go home |

The backend must call `on_step()` once per control step (or per chunk). That call publishes the views, feeds the
watchdog and raises `StopRequested` / `AttemptAborted` inside the skill, which is how Stop and the watchdog interrupt it.

`task` is the orchestrator's `VlaTask` as a dict (`brick`, `brick_source`, `brick_xyz` = green crosshair, `goal`,
`goal_xyz` = blue circle, `prompt`, `skill`).

## Debug features

- Every stage card: backend switch, status, last latency, last detail. Click it for the backend list and what each
  placeholder still needs.
- Events: everything each stage received and returned, filter by stage, click for the full JSON.
  The same lines go to `runs/chain/<session>/events.jsonl` (link "session log"); recordings go to `audio_NNN.wav`.
- Inspector tabs: event, stage, world (bricks and plates with positions, joints), watchdog (attempt history, settings).
- Fault injection for the next policy attempt: `inject miss` (jaws close 5 cm above the brick), `inject stall`
  (the policy does not move). Use them to watch the ladder work.
- Pick budget, real-time pace, review-transcript-before-sending, scene seed and brick count.
- Stop: the button, or the word "stop" typed or spoken; it bypasses the planner.

## Tests

`python -m pytest tests/test_chain_watchdog.py tests/test_chain_planner.py` (21 tests, no simulator needed).
