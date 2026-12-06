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

## IK + VLA fusion: rehearse in the twin, play on the arm (`fusion.py`, `peter.py`, `sim_vla.py`)

Policy ids on the real rigs (`--rig mock|dry|live`): `fusion:ik`, `fusion:<checkpoint>` and
`fusion:smolvla/peter_smolvla_sim_grasp_release_v4` (Peter's pipeline). Every pick is first run in a physics twin of the
table (SO101Env built from the tracked bricks and plates with `scene_spec`, arm at the real joints, training
cameras): the VLA `samples` times, then the IK teacher if `ik_fallback`. Only an attempt that held and lifted the
brick, pushed no other brick more than 20 mm and kept the tool out of the table is played on the arm, joint target
by joint target through the rig's safety layer (gripper through the training calibration, see `RealRig.twin_m100`).
The place is rehearsed the same way, continuing in the twin the executed pick left. SimRig (`--rig sim`) offers
`peter:<s4>` and drives every VLA through the same `sim_vla.py`.

Peter's pipeline (`peter.py`) = the real-arm script `~/smolvla_grasp_test.py -c s4 --go --sort` in sim: IK start
5.5 cm over the brick top, s4 grasp (20 actions/chunk, closes fully only below 2 cm, holds still while the jaws
shut, 2 s after the close), IK carry at 14 cm via x 22.5 cm, s4 release (5 s, script opens if it drifts 7 cm).

| API | what |
|---|---|
| `GET /api/state` → `rehearsal` | `{mode, samples, ik_fallback, table_z_mm, twin_profile, servo_dr, pending, attempts[]}`; attempt = `{id, phase, strategy, brick, goal, ok, detail, veto, steps, lift_mm, min_dist_mm, knocked, status, real, frames, plan_steps}`; status rehearsing → reached/failed → waiting → executed → real_ok/real_failed |
| `GET /api/frame/twin` | the newest rehearsal frame (twin through the real top and side cameras), live while it runs |
| `GET /api/rehearsal[/<id>[/sheet\|/frame/<i>]]` | all attempts, one, a 6-frame strip (JPEG), any recorded frame (every 3rd step) |
| `POST /api/rehearsal {"approve": true\|false, "id": n}` | approve mode: play or drop the waiting attempt |
| `POST /api/rehearsal {"mode": "auto"\|"approve", "samples": n, "ik_fallback": b, "table_z_mm": z, "twin_profile": "full_dr"\|"nominal"}` | settings (also `/api/config {"rehearsal": {...}}`) |

Start flags: `--fusion-samples 3 --fusion-mode auto|approve`.

## The sort demo as the worker (`--rig sort`, `rig_sort.py`) and "try in sim, run in real" (`--gate`)

`--rig sort` makes Peter's real-arm script the chain's worker: `~/smolvla_grasp_test.py -c s4 --go --sort` (what
`~/sort_demo` runs; origin/peter-dev `so101-lab/scripts/`) runs **unchanged** in a thread of the chain server. The chain
steers it from outside (the brick it may see, the plate of the task) and reads its output (prints → events, its web
view → frames `top`, `wrist`, `p_hand`; `overlay` = its table view with B#/G# for Gemma). The world and IDs come from
the script's own detections in its fitted map. Pick and place are fused into one task (the script carries right after
its grasp); a missed brick is retried by the script (3 tries), "out of reach" and "every brick had 3 tries" end the
task and Gemma asks the operator. Policies: `sort:s4` (default), `sort:release-script`, `sort:scripted` (IK only).
`--rig sort-fake` runs the same with the fakes of Peter's `grasp_flow_test.py` (FK arm, still pictures): no hardware.

**Starting `--rig sort` starts the script: like `~/sort_demo` it needs the arm parked at rest, switches torque on and
goes to its survey pose at once.** STOP = the script's Ctrl+C (it parks the arm); E-STOP also switches torque off.

`--gate advisory|gate|approve|off` (default advisory, rigs with `gate_state()`: the sort rig): before the real worker
runs a task, the twin rehearses the same task from the tracked table with the sim port of the sort demo
(`peter.py`, matched to the 22:37 script: IK start, s4 grasp, rescue close, script lift, IK carry, s4 release with the
script fallback). advisory = always run, show and log the twin's verdict; gate = run only what the twin finished;
approve = a finished rehearsal waits for `POST /api/rehearsal {"approve": true}`. `state.gate.record` / `agreement`
compares the twin's verdict with the real outcome per task (calibrate before trusting `gate`). Settings:
`POST /api/config {"gate": {"mode": "gate", "samples": 2}}`, twin physics `{"rehearsal": {"twin_profile": "nominal"}}`.

Intel laptop, when the arm is free (park it at rest first; Studio and `~/sort_demo` must not hold arm or cameras):

    systemd-run --user --unit=so101-chain -p MemoryMax=12G -p MemorySwapMax=0 \
      -p WorkingDirectory=~/intelhack-main/so101-lab /usr/bin/env \
      PYTHONPATH=~/intelhack-main/so101-lab SO101_SERVO_DR=real MUJOCO_GL=egl \
      ~/so101-vla-env/bin/python -u -m src.chain.server --rig sort --planner gemma \
      --gemma-url http://<robot-laptop-ip>:18790/v1 --bind 0.0.0.0 --port 18800 --device xpu --gate advisory --gate-device cpu

then the chain page http://<robot-laptop-ip>:18800 or the brickd console :18801.

### Anomaly inspection on request (`inspect_auto.py`, sort rig `investigate`)
Gemma inspects only when the operator asks to look for anomalies/defects/marks. The plan is then
`Pick up B# → IK investigate`; the sort script grasps and **pauses holding the brick** (hook on its "GOT THE BRICK"),
and the chain runs **station_capture.py's inspection loop** (imported from `~/station_capture.py`, the loop that collects
the classifiers' data): via the loading pose to its STATION pose, wrist rolls −140…140° in 35° steps at tilts 0 and
−15° (jaw tips kept by IK), the side D415, `side_crop()` (the training crops). **Early exit:** a view with a circle or
cross (classifier ≥ 0.8) or a PatchCore defect, confirmed on a second frame at that pose, ends the sweep; a clean brick
gets all 18 views (~34 s on the fake arm). Auto-sort uses tilt 0 only with a shorter settle. Then back to where the
script paused. Every crop is scored by **PatchCore** (general anomalies; median per view, worst view decides; thresholds from `calibration.json`) and
the **mark classifier** (circle / cross / clean; `good`/`clean` count as clean). The default sim PatchCore gets
masked crops (as it was fitted); a model passed with `--inspect-patchcore` gets the station crops as they are. Report: `verdict`, `label`
(circle, cross, clean, defect = anomaly that is neither, uncertain), `score`, per-view numbers. Gemma maps labels to
goals from the operator's words ("crosses → pink, circles → cyan, clean → green, rest → pink") and drops the brick;
the paused script resumes and releases into that plate.
Models: `--inspect-cls <yolo .pt|openvino dir>` and `--inspect-patchcore <model.xml|dir>`. **The defaults are the
sim-trained ones** (IntelHack `so101-sorter-vision/vision_v6r` classifier, `so101-anomalib-inspection/patchcore_v1`):
on real crops (checked on top-camera crops) PatchCore gives 0.83–1.0 for clean bricks and the classifier says clean 1.0, so every real
brick comes out "defect" — pass the real fine-tuned 3-class YOLO and a PatchCore fitted on real clean crops.

### Auto-sort: no text, every brick into the 3 plates (`POST /api/autosort`, page buttons "Sort all")
Loops over every free brick (nearest to the middle first, each tried once; the sort script retries a grasp itself)
until none is left or STOP: `{"by": "colour"}` = fastest, no inspection, the sort demo's rule (green → green,
blue → cyan, rest → pink), pick and drop fused into one script run; `{"by": "class"}` = pick, quick inspection
(3 wrist rolls × 2 frames), drop by label (default clean → green, circle → cyan, cross / defect / uncertain → pink;
override with `"map": {"circle": "G3", "clean": "green", ...}`, goal IDs or plate colours). Summary in the chat.

### Moved bowls and plates
Bricks are found fresh for every task (the script's own search). Plates: the sort script looks once before the grasp,
so the sort rig looks again **right before every carry** (when the script has the brick, and again after an
inspection) with the script's own plate finder and map, and updates its plate list in place: the IK carry goes to
where the plate is now (fake-arm test: plate moved 46 mm during an inspection → carried to the new place). A plate
the arm hides keeps its last position. The chain also takes every goal's current position (by its ID) right before
each drop-off (`Chain._goal_now`, all rigs; event `goal_moved` when it moved > 10 mm since the plan).

### Touching bricks: clusters (`rig_sort._find_clusters`, `separate`, `POST /api/separate`)
The script's finder drops blobs that are not a single brick (> 4200 mm² or not rectangular). The sort rig keeps them
as **clusters** (same mask and map as the script): centre, long axis, size, area, estimated count, colours, and the
members our YOLO tracker separates inside (frame `fits`). They are in `world.clusters` and outlined orange on the
planner picture. **Separating:** the closed gripper runs straight through the cluster's middle at 12 mm (first run
across its long axis, the next along it) with the script's IK and driver while the script waits; then the bricks
are looked at again. Auto-sort does this by itself once no single brick is left (up to 3 rounds); the page has a
"Separate clusters" button. Fake-arm test on a real frame (cyan 2x3 + blue 1x2 + green 2x4 touching): found as one
cluster (112×62 mm, ~3), run executed, arm back at its waiting pose. Not yet tried on the real arm.
