# The chain: speech → plan → world → policy → arm (SO-101 brick sorting)

One server that turns a spoken or typed instruction into arm motion on the real SO-101, and one web page that shows
every step of it. It combines the team's pieces into a single pipeline:

```
 operator ──speech/text──▶ Parakeet (STT) ──▶ planner: Gemma 4 E4B (tool calls) or keyword rules
                                                   │  sees: the table as IDs (B# bricks, G# plates, C# clusters)
                                                   ▼
                          compiled tasks (pick / place / inspect / layout)  ──▶  watchdog (retries, limits)
                                                   │
                     ┌─────────── rig (one of) ────┴──────────────────────────────────────────┐
                     │ sort    Peter's real-arm sort script (s4 SmolVLA grasp/release + IK)   │ ← the demo worker
                     │ live/dry/mock/replay   our real-rig backend (VLAs, IK teacher, fusion) │
                     │ sim     MuJoCo stand-in                                                │
                     └────────────────────────────────────────────────────────────────────────┘
                     around every rig: drift-corrected top-camera tracking, 3D brick fits, textures,
                     clusters of touching bricks, physics-twin rehearsal ("try in sim, run in real"),
                     PatchCore + YOLO inspection on request
```

Pages: **chain page** `http://<host>:18800` (debug + demo) and the team's **brickd console** `http://<host>:18801`
(3D twin; it only proxies `/api/*` to this server).

---

## 1. Run it

**Intel laptop, real arm (the demo).** Park the arm at rest; nothing else may hold the arm or cameras (Studio,
`~/sort_demo`, `station_capture`); `touch ~/ik_teacher/PAUSE` so the IK-teacher watcher does not start runs.

```bash
systemd-run --user --unit=so101-chain -p MemoryMax=14G -p MemorySwapMax=0 \
  -p WorkingDirectory=~/intelhack-main/so101-lab /usr/bin/env \
  PYTHONPATH=~/intelhack-main/so101-lab SO101_SERVO_DR=real MUJOCO_GL=egl \
  ~/so101-vla-env/bin/python -u -m src.chain.server --rig sort --planner gemma \
  --gemma-url http://<robot-laptop-ip>:18790/v1 --bind 0.0.0.0 --port 18800 --device xpu --gate off
```

Starting `--rig sort` starts the sort script: like `~/sort_demo` it switches torque on and goes to its waiting pose
at once. Stop it with **STOP** on the page (the script parks the arm at rest, torque off there), then
`systemctl --user stop so101-chain`. Gemma runs separately (`bash scripts/gemma_server_intel.sh start`, unit
`so101-gemma`, `http://<robot-laptop-ip>:18790/v1`).

**Without hardware (any laptop).**

```bash
cd so101-lab
python -m src.chain.server --rig sim --planner rules                 # MuJoCo stand-in
python -m src.chain.server --rig sort-fake --sort-dir <dir with the sort script> --planner gemma   # the sort worker on a fake arm
python -m src.chain.server --rig replay --session <LeRobot session> --episode 3                    # real images, recorded joints
```

`sort-fake` needs the sort script and its helpers in `--sort-dir` (on the Intel laptop: `~`), the stills
of Peter's `grasp_flow_test.py`, and runs his fakes (FK arm, still pictures, scripted policy).

---

## 2. Rigs (`--rig`)

| rig | cameras | arm | worker / policy | use |
|---|---|---|---|---|
| **`sort`** | the script's top + hand (+ side for inspection) | the script's driver | **Peter's sort script**: IK start → s4 grasp → IK carry → s4 release, his fallbacks | **the demo** |
| `sort-fake` | still pictures | FK fake | same script, scripted fake policy | test the sort worker without hardware |
| `live` | D415 top/side, hand cam | follower, torque with `--armed` | any LeRobot checkpoint, IK teacher, fusion (`fusion:*`) | our own real-rig backend |
| `dry` | live | read only | as live | perception and policy inputs on the rig, no motion |
| `mock` | one recorded frame | software arm | IK teacher | IK teacher / fusion end to end without hardware |
| `replay` | recorded session | recorded joints | recorded actions | the real path on real images |
| `sim` | MuJoCo | MuJoCo | scripted IK, any VLA (`sim_vla.py`), Peter's pipeline in sim (`peter:<s4>`) | planner demos, Gemma simulations |

Every rig implements the same small contract (section 6), so planner, watchdog, page and API never change.

---

## 3. What happens to an instruction

1. **Speech** (`speech.py`): Parakeet TDT 0.6B v3 on the CPU, or typed text, or the browser's speech API. "stop"
   (spoken or typed) bypasses the planner.
2. **World** (rig): bricks, plates, clusters with stable IDs. On the sort rig: the script's own detections in its
   grasp-fitted map, sizes from our 3D fits, touching bricks as clusters (section 5.4).
3. **Plan** (`src/orchestrator/gemma.py` via `gemma_client.FastChat`, or `planner.py`): Gemma gets the planner
   picture (table view with IDs) and a scene table (`B3: red 2x2 brick, footprint 4 studs, …`), calls tools
   (`describe_scene`, `choose_targets`, `arrange`, `submit_command_chain`, `rerun_inspection`, `continue_chain`,
   `ask_operator`) and submits a command chain (`Pick up brick B3`, `Drop off at goal object G1`, `IK investigate`,
   `Drop off at place P2`). 7–10 s per plan on the Intel Arc (llama.cpp Vulkan, prompt cache warm).
   `auto` = keyword rules when they are sure, Gemma otherwise; Gemma unreachable → rules.
4. **Compile** (`src/orchestrator/commands.py`): tasks `pick`, `place`, `pick_place` (fused on the sort rig),
   `place_ik` (layout places with exact yaw), inspection routines.
5. **Execute** (`Chain.pick/place/investigate` in `server.py`): watchdog per task, events per step, frames to the
   page; an inspection report goes back to Gemma, which decides the drop-off.
6. **Report**: chat, events (`runs/chain/<session>/events.jsonl`), the page's stage cards and latencies.

---

## 4. API

All JSON. `GET /api/state?after=<rev>` returns 204 when nothing changed (the page polls it).

### Read

| Route | Returns |
|---|---|
| `GET /` | the chain page |
| `GET /api/state` | everything the pages show (below) + the last 160 `events` |
| `GET /api/frame/<name>` | JPEG of a frame (names below) |
| `GET /api/rehearsal` | twin rehearsal attempts (`fusion.Fusion.to_json`) |
| `GET /api/rehearsal/<id>` · `…/<id>/sheet` · `…/<id>/frame/<i>` | one attempt · 6-frame strip (JPEG) · one recorded frame |
| `GET /api/session.jsonl` | this session's event log |

`/api/state` fields: `phase` (`loading|idle|planning|running|asking`), `mode`, `stages[]` (`id`, `label`,
`backend`, `backends[]` with `ready`/`needs`, `status`, `detail`, `latency_ms`, `runs`), `chat[]`
(`role` operator|planner|robot|system, `text`, `meta.ask`), `chain` (`instruction`, `planner`, `status`,
`steps[]` with `status`/`detail`/`attempts`), `watchdog` (task, ladder, attempts, picked, config), `live`
(step, gripper, held, lift_mm, goal_dist_mm), **`world`** (twin message v1: `bricks[]` id/name/kind/color_name/pos/
quat/held, `bins[]` id/name/kind/color_name/pos/radius, **`clusters[]`** pos/yaw_rad/size_mm/area_mm2/n_est/colours/
members, `ext`), `scene` (IDs for chips), `frames` (`{name: rev}`), `arm` (armed, teleop, phase), `rehearsal`,
`gate` (mode, samples, record, agreement), `config`.

Frames: `top`, `wrist` (hand), `inspect` (side), `overlay` (planner picture with B#/G#/C#), **`fits`** (the
tracker's 3D brick boxes, plate rims, drift), **`textures`** (unwrapped faces per brick), `twin` (rehearsal),
`p_top`/`p_side`/`p_hand` (exactly what a VLA got), `p_inspect` (inspection crop).

### Act

| Route | Body | Does |
|---|---|---|
| `POST /api/say` | `{"text": "...", "source": "typed"}` | run an instruction (or answer the pending question) |
| `POST /api/audio` | 16 kHz WAV bytes | Parakeet → `say` |
| `POST /api/stop` | `{}` | stop; the sort script parks the arm |
| `POST /api/estop` | `{}` | stop + torque off on every servo |
| `POST /api/autosort` | `{"by": "colour"\|"class", "map": {"circle": "cyan", …}}` | sort every free brick, no planner (5.6) |
| `POST /api/separate` | `{}` or `{"cluster": n}` | run through touching bricks (5.4) |
| `POST /api/reset` | `{"seed", "count", "shapes", "colors"}` | new scene (sim) / look again (real) |
| `POST /api/config` | see below | switch backends and settings |
| `POST /api/rehearsal` | `{"approve": true\|false, "id": n}` or rehearsal settings | approve a twin rehearsal / settings |
| `POST /api/torque` | `{"on": true, "force": false}` | follower torque (live rig) |
| `POST /api/teleop` | `{"on": true}` | leader arm drives the follower (live rig) |
| `POST /api/aim` | `{"brick": "B2"}` | IK hover over a brick, report target vs FK (live rig) |

`/api/config` keys: `{"stage": "plan"|"policy"|"speech"|…, "backend": id}` (policy switches load in the worker),
`realtime`, `gemma_url`, `review_speech`, `fault: "miss"|"stall"`, `clear_faults`, `watchdog: {pick_budget_steps,
attempt_limit_steps, ladder, …}`, `gate: {mode: off|advisory|gate|approve, samples}`, `rehearsal: {mode, samples,
ik_fallback, table_z_mm, twin_profile}`, `residual: {gain}`.

### Start flags (most used)

`--rig`, `--planner rules|gemma|auto`, `--gemma-url`, `--speech`, `--bind`, `--port`, `--device` (VLA), `--detector-device`
(YOLO: auto/cpu/npu), `--gate off|advisory|gate|approve`, `--gate-device`, `--residual-gain 0.6`, `--inspect-cls`,
`--inspect-patchcore`, `--inspect-device`, `--sort-policy s4|grabplus|<folder>`, `--sort-dir`, `--sort-top/--sort-hand` (fake stills), `--checkpoint`,
`--policy`, `--fusion-samples`, `--fusion-mode`, `--armed`, `--max-step-deg 3`, `--torque-pct 50`, `--pick-budget`.

---

## 5. Design decisions (and why)

### 5.1 The sort demo script is the worker, unchanged
`--rig sort` runs Peter's `~/smolvla_grasp_test.py -c s4 --go --sort` (what `~/sort_demo` starts) **in a thread of
the chain server, without modifying it**. *Why:* it is the only grasp pipeline that works reliably on the real arm
(its own start pose, s4 grasp, rescue close, script lift, far-plate spots, release fallback, retries), it keeps
improving on `peter-dev`, and a fork would drift. The chain steers it from outside through module globals only:

| hook | how |
|---|---|
| which brick | `ik_start.find_bricks` wrapped: nothing while no task (the script waits), only the task's brick otherwise (same colour, nearest; up to 12 cm after a miss pushed it) |
| which plate | `BIN_OF_BRICK = {colour: plate}` + `ik_teacher_lib.find_plates` filtered to that plate |
| progress | its `print` and its web view (`arm_view.ViewServer`) replaced: lines → events and outcomes (`GOT THE BRICK`, `missed`, `released into…`, `putting the brick back`, `every brick left had…`), pictures → frames |
| policy | `Policy` cached across restarts and wrapped (grasp residual, 5.5) |
| stop | one `KeyboardInterrupt` in its thread = its own Ctrl+C path (summary, park, torque off at rest) |

Pick and place are **fused** into one task on this rig: the script carries right after its grasp, so it needs the
plate with the brick. For an **inspection** or a **layout place**, the script grasps and then **pauses holding the
brick** (inside its "GOT THE BRICK" print) until the chain has inspected it or placed it itself.

**Grasp/release checkpoint: s4 or GRAB+.** The script's `-c` is chosen by the chain: `--sort-policy s4` (default),
`grabplus` or any checkpoint folder, switchable on the page (`sort:s4`, `sort:grabplus`, each also with a scripted
release). GRAB+ is s4 trained on (Modal run `sk1_grabplus_all_s4init_26k`: 1x2, 1x4, plates, bricks on their side,
the whole reachable table, tight spots) with the same inputs, outputs and prompts, so the script runs it unchanged;
sim grid eval on the same 108 trials: grasp 78 % (step 10000) vs s4 43 %. `bash scripts/pull_grabplus.sh --intel`
pulls the newest saved step from the Modal Volume and points `~/so101-models/grabplus_latest` at it on the Intel
laptop. The twin gate and the sim rig (`peter:smolvla/grabplus_latest`) follow the same checkpoint. Caveats: no
OpenVINO IR for GRAB+ yet (the script falls back to PyTorch XPU, ~143 ms/chunk instead of ~51 ms); the script still
closes only below 2 cm absolute, so tall bricks that GRAB+ grips at 2–3 cm get the rescue close; the grasp residual
was measured on s4; not yet tried on the real arm.

### 5.2 Gemma plans, the operator decides the rules
- Gemma sees IDs, sizes as footprints (from our 3D fits; the script's own sizes mistake 2x2 for 2x4), plates,
  clusters, and the planner picture. It reasons about order itself ("by size, increasing left to right" → it ranks
  footprints and calls `arrange` with an arc; the tool computes reachable places and checks spacing).
- **Inspection only on request** ("look for anomalies", "check for defects"). Then the plan is `Pick → IK investigate`,
  the report carries `verdict` and `label` (circle / cross / clean / defect / uncertain), and Gemma maps labels to plates
  from the operator's words (a map for known labels, the operator's description for the rest, or it asks).
- Rules planner as a fallback and for speed; "stop" never goes through a model.

### 5.3 Two detectors, each for what it does best
- **Positions and "which bricks exist"**: the sort script's colour-blob finder in its own table map. That map was
  fitted to where human operators closed the gripper (78 grasps, 6 mm) and re-aligns to a reference picture on every
  frame, so the arm's targets come from the same frame the arm was calibrated in.
- **Sizes, 3D boxes, textures, cluster members**: our YOLO11n-seg tracker (`perception.py`, `FitsView`), matched to
  the script's bricks by raw pixel; sizes are a vote over the last 7 fits (one frame with the arm passing can't flip
  them).
- *Known weakness:* the world list is rebuilt from the script's latest look, so it thins out while the arm crosses
  the view; YOLO has no yellow class and misses a cyan brick on the cyan plate.

### 5.4 Touching bricks: clusters, separated by running through them
The script's finder drops blobs that are not one brick (> 4200 mm² or not rectangular). The sort rig keeps them as
**clusters** from the same mask (centre, long axis, size, estimated count, colours, members from YOLO), outlines them
orange (`C1 ~3 touching`), and **separates** them: the closed gripper runs straight through the middle at 12 mm, first
across the cluster's long axis, then along it, with the script's IK and driver while the script waits; then the table
is looked at again. Auto-sort does this itself when no single brick is left (≤ 3 rounds).

### 5.5 Grasp residual (sim-to-real nudge)
42 real s4 grasps closed on average **12 mm short in x** (hits and misses alike; misses add 9–15 mm spread); in the sim
twin s4 closes centred → a sim-to-real offset. The sort rig wraps s4's chunks: below 6 cm (full strength at 3 cm) one
damped least-squares Jacobian step per action pulls the gripper's xy toward the brick centre the script chose,
`gain` 0.6, ≤ 20 mm per action, height and gripper untouched. Off with `--residual-gain 0` or
`POST /api/config {"residual": {"gain": 0}}`.

### 5.6 Auto-sort
`POST /api/autosort` / page buttons: every free brick, nearest the middle first, until none is left or STOP; failed
bricks get a second pass at the end. `colour` (fastest, no inspection, the demo's rule green → green, blue → cyan,
rest → pink), `class` (pick, quick station inspection, drop by label; default clean → green, circle → cyan,
cross/defect/uncertain → pink, override with `map`).

### 5.7 Inspection: PatchCore + mark classifier on the station loop
`inspect_auto.py` scores crops with PatchCore (general anomalies, thresholds from `calibration.json`, worst view
decides) and an Ultralytics classifier (circle / cross / clean; `good`/`clean` = clean). The motion and crops are
**`station_capture.py`'s loop, imported as is** (the loop that collects the classifiers' data: STATION pose, rolls
−140…140° in 35° steps, tilts 0/−15° with the jaw tips kept by IK, side D415, `side_crop`), with an **early exit**: a
confirmed circle/cross or PatchCore defect ends the sweep. *Why the same loop:* the models only work on the crops they
were trained on. Models: `--inspect-cls`, `--inspect-patchcore`. The defaults are sim-trained and call every real brick
a defect — pass the real ones.

### 5.8 Try in sim, run in real (`fusion.py`, `--gate`)
A **physics twin** of the table (the training simulator, built from the tracked bricks and plates with the
randomizer's `scene_spec`, arm at the real joints, the training cameras) rehearses a task before the real arm moves.
- Sort rig: the twin runs the sim port of the sort demo (`peter.py`: same start pose, s4, rescue close, script lift,
  IK carry, release fallback). `--gate advisory` (show and log, always run real), `gate` (run only what the twin
  finished), `approve` (operator approves each rehearsal). `state.gate.record/agreement` logs twin vs real.
- Real rig (`fusion:<checkpoint>`): VLA tries in the twin, IK fallback, the winning joint trajectory is played on the
  arm through the safety layer.
- *Status:* the twin is stricter than reality today (physics with the real servo profile); keep `advisory`/`off` until
  the agreement log says otherwise.

### 5.9 Calibration
- **Top camera drift:** the camera moved ~13 mm last night. `TopGeometry.align` measures the live view against the
  reference view of the map (ORB homography on the static scene, every 3 s) and applies it **to coordinates**
  (`DriftCamera`); frames are never resampled. Detection runs on raw frames; the top-down warp exists only for
  policies trained on it.
- **3D top camera:** factory D415 intrinsics + a pose fitted to the depth-measured table (605 mm, 34°; 4 mm against
  the grasp-fitted table map), `configs/calibration/top_camera_3d_2026-12-05.json`. Used for everything off the table
  plane (brick top faces, plate rims, parallax); positions on the plane stay with the map.
- **Gripper units:** the 14:12 recalibration moved the gripper zero ~560 ticks; twin ↔ real gripper goes through the
  training calibration (`RealRig.twin_m100`).
- *Open:* joint zero offsets (our fit vs the training conversion disagree by several degrees), side camera.

### 5.10 Things that move
Bricks are found fresh for every task. Plates are looked at again **right before every carry** (the sort rig updates
the script's plate list in place) and the chain re-reads every goal's position by ID before each drop-off
(`Chain._goal_now`, event `goal_moved`).

### 5.11 Safety
- STOP is one interrupt; the script parks the arm and switches torque off at rest. (A double interrupt once skipped
  the park; `_check_stop` now raises once per stop.) E-STOP also switches torque off immediately.
- The chain's watchdog never aborts the sort script mid-motion; limits are task-level: 3 misses per brick, a brick
  not seen for 15 s after a miss, 150 s without an answer → a failed attempt, the planner/operator decides.
- Torque-on runs only with the owner present; the server runs as a user unit with `MemoryMax`; on the Intel laptop
  check `fuser /dev/ttyACM1 /dev/video*` before starting.

---

## 6. Rig contract (for a new backend)

| method | returns |
|---|---|
| `world()` | twin message v1 (+ `clusters`, `ext`) |
| `frames(highlight)` | `{name: RGB}` |
| `obs(task, step)` | `watchdog.Obs` (gripper, held, lift_mm, goal distance) |
| `attempt_pick(task, strategy, fault, budget)` · `place(task)` · `investigate(...)` | `{ok, detail}` · inspection report |
| `refresh(ids)` · `recover()` · `reset(...)` · `halt(estop)` | — |
| attributes | `ids` (SceneIds), `overlay`, `mode`, `ladder`, `pick_budget`, `fuse_pick_place`, `stage_backends`, `live_frames` |
| optional | `policy_options/set_policy`, `arm_status`, `set_torque/set_teleop/aim`, `gate_state` (enables `--gate`), `separate`, `residual_gain` |

The rig calls `on_step()` per control step (or, like the sort rig, the chain calls it while it waits); that publishes
frames, feeds the watchdog and raises `StopRequested` / `AttemptAborted`. Errors that should count as a failed
attempt subclass `rig_real.RigError`.

---

## 7. Measured (real arm unless noted, 2026-12-05/06)

| what | result |
|---|---|
| Gemma → sort script, "put the red brick in the green plate" | done in 30 s (3.8 s in Gemma) |
| Colour auto-sort, 14 bricks | **10 sorted in 372 s** (second pass recovered 2; misses: grasp ×2, pushed away ×2) |
| s4 grasps without residual (42 trials, `~/grasp` + chain) | 22 hits; all closed ~12 mm short in x |
| With residual | red 2x2 ✓, cyan 2x3 ✓ (first try), yellow 2x4 gripped but slipped on the lift — too few to quantify |
| Half circle by size (Gemma + layout + IK placement) | placement at P1 exact; Gemma's order 6/7 right with footprints; run stopped on bricks outside s4's area |
| Tracking vs FK at grasps | median 4 mm (drift-corrected map) |
| Top camera drift, last night | 3.6 px → 16 px; corrected to 0.3–0.5 px |
| 3D camera (depth + factory K) vs map | median 4.2 mm |
| Twin rehearsal of the sort demo (sim) | s4 picks + releases in the twin; stricter than reality with the real servo profile |
| Inspection loop | 18 views ~34 s (fake arm); early exit on the first confirmed hit |

---

## 7b. Added on the real arm, night of 2026-12-06 (GRAB+ 10k, auto-sort by class)

- **Start / restart on the Intel laptop:** `bash ~/chain_grabplus10k.sh` (refuses while the arm port is held), `bash ~/chain_restart.sh`
  (STOP, park at rest with station_shots if needed, start again; a STOP while the script waits at its loading pose does not park).
- **Worker:** `--sort-policy s4|grabplus|<folder>`; `scripts/pull_grabplus.sh [step] --intel`. Grasp residual `/api/config {"residual":{"gain":g}}`.
- **Plates:** one survey-pose look at the start (`SortRig._scan_once`), plate outlines remembered and persisted
  (`~/.cache/so101-chain/plates.json`), RANSAC rim fit for half-hidden plates (`perception._rim_ransac`).
- **Bricks:** every brick gets a planner ID: the script's finds, plus the tracker's bricks in plates and touching bricks the script
  skips (graspable by ID: a script brick dict is injected for that task). Positions smoothed per name; 3D fits held steady per track.
  Clusters larger than ~4 bricks are never run through.
- **Overhead camera:** colour 1920x1080 + depth via `topcam_hires.py` (the script still gets 1280x720). Depth heights
  (`HeightMap`) refit each brick at its measured top; textures from the full-res frame; page card "depth".
- **Inspection:** station_capture's sag correction in the sweep; YOLO-only 3-class decision by default (`SO101_INSPECT_DECIDE=combined`
  for PatchCore + classifier); station mask keyed on the brick's known colour; evidence per brick in
  `~/so101-data/chain_inspections/<date>/<time>_<B#>/` (masked crops, side pictures with the crop box, frames.json, report, sheet) and
  page card "inspect_sheet". Early decision from the overhead face textures (`pre_inspect`, >= 0.9 circle/cross skips the station).
- **Auto-sort:** `POST /api/autosort {"by":"class","keep":true}` keeps waiting for new bricks until STOP; class map
  clean -> green, circle -> pink, cross -> cyan, rest -> pink; lost-brick clock 5 s from the miss; unreachable bricks not retried.


### s4-low and XO (2026-12-06 morning)
- `sort:s4low` = s4 finetuned on the calm teacher (low grasp, one straight descent, ramped jaws), same I/O as s4/GRAB+.
- `sort:xo` = XO does more of the task itself: the rig's captured Arm replaces the script's IK approach with XO's
  nav_pick (X on the brick, from the Build home) and its IK carry with nav_place (O on the drop spot, from the
  station); IK only touches up beyond 2 cm (pick) / 3 cm (place). XO's grasp and release run in the script's own loops
  (XO treated as a sim-convention policy, top input = canonical z=0 view with the marker). `sort:xo-ik` = IK nav, XO
  grasp/release. Start with `bash ~/chain_policy.sh s4low|xo|grabplus|s4` on the Intel laptop.

## 8. Known limits

- s4 grasps only in its training area (x 21–36 cm from the base, |y| < 9 cm) and has never seen 1x2 bricks.
- The sort script's finder skips touching bricks (now: clusters + separation, not yet tried on the real arm).
- Default inspection models are sim-trained (see 5.7); real ones are being trained from `station_capture` data.
- Joint zero offsets unresolved; side camera uncalibrated; the twin gate is not yet calibrated against reality.
- YOLO: no yellow class; cyan on cyan undetected; plate rim fits a few mm off.

---

## 9. Files

| file | what |
|---|---|
| `server.py` | `Chain` (planner, watchdog, execution, auto-sort, gate), HTTP API, `SimRig` |
| `rig_sort.py` | the sort script as the worker (hooks, hold mode, inspection, layout placement, residual, clusters, separation) |
| `rig_real.py` | our real-rig backend (follower, cameras, VLAs, IK teacher, fusion play) |
| `follower.py` | Feetech bus, calibration, follower arm, teleop |
| `perception.py` | top geometry (drift, 3D camera), YOLO detector, tracker, plate/brick fits, planner view, `FitsView` |
| `fusion.py` · `peter.py` · `sim_vla.py` | physics twin + rehearsal · the sort demo in sim · checkpoints driving a MuJoCo arm |
| `inspect_auto.py` | PatchCore + classifier scoring, inspection report |
| `watchdog.py` · `planner.py` · `gemma_client.py` · `speech.py` | watchdog · keyword rules · fast Gemma client · Parakeet |
| `chain.html` | the page |
| `../orchestrator/` | Gemma tools, scene IDs, command compiler, layouts |
| `../../scripts/perception_testcase.py` | the tracker on a recorded top video: 3D boxes overlay + textures |
| `../../configs/calibration/top_camera_3d_2026-12-05.json` (+ `top_ref_*.jpg`) | 3D top camera and drift reference |

Tests: `python -m pytest tests/test_chain_*.py tests/test_orchestrator.py` (85, no hardware).
