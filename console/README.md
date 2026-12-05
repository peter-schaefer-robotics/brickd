# brickd run console

One page to talk to the arm and watch the run: voice or text in, Gemma's plan, every stage of the chain, the 3D
twin, camera and policy views, pick attempts, latencies, conversation and events. Stop and E-stop are always
on screen.

It does not run anything itself. It shows and drives the **chain server** (`so101-lab/src/chain/server.py`,
port 18800), which runs speech → plan → world → render → policy → watchdog → arm. Whatever rig, planner or
policy that server is set to (sim, replay, dry, live; keyword rules or Gemma; IK teacher, SmolVLA, Pi0.5, …)
shows up here unchanged. The page reads the method names from the server and offers them on each station.

## Run

```bash
# 1. the chain server (owner's command, see so101-lab/src/chain/README.md), e.g. the sim:
#    python -m src.chain.server --planner gemma          # http://127.0.0.1:18800
# 2. the console, on the same laptop:
python3 so101-twin/web/console/serve.py                 # http://127.0.0.1:18801
python3 so101-twin/web/console/serve.py --chain http://127.0.0.1:18800 --port 18801
```

Open http://127.0.0.1:18801 **in a browser on the laptop**: browsers allow the microphone only on localhost or
HTTPS. From another machine (`--bind 0.0.0.0`) everything works except the microphone; type instead.

Without a chain server behind it (opened as a file, from the artifact, or with `#demo`) the page plays a
**demo run**: three spoken instructions, Gemma's tool calls, a missed grasp the watchdog retries, pick and place
in the 3D twin. It is labelled "demo · sample run, not live data". The demo's latencies are today's measurements
where we have them: tracker 23 ms, drawing 27 ms, SmolVLA chunk about 350 ms, Gemma about 4 s. Speech (412 ms)
is a placeholder.

## Using it

The screen follows the brickd design sheet: a black stage, white words, colour only on the bricks.

- **Headline**: one sentence says what is happening: *Ready.*, *Listening.*, *Thinking.*, *Picking B2.*,
  *Placing on G3.*, *Done.*. When the robot asks something, the question becomes the headline. Under it: the
  instruction, and one dot per step (white = done, red = failed). A miss shows as a red *Missed* with its reason.
- **Numbers** (right): Plan and Policy latency of the last call, Cycle time of the run, Picks over tries; each
  with the worst case this page has seen.
- **Talk**: the round button or hold space, then let go. Parakeet transcribes on the laptop. Or type and press
  Enter. "stop", typed or spoken, stops without the planner.
- **Stop** = `esc`, also while the 3D scene has the focus. **E-stop** (torque off) shows only when a real arm is on.
- **Twin / Pipeline**: the switch at the top. Pipeline opens the camera and the policy input beside the twin
  (1 camera, 2 twin, 3 policy input): the view for presenting the method.
- **Details** holds everything else:
  *Run* (instruction, steps, Gemma's explanation and model calls, pick attempts, conversation),
  *Methods* (each stage with its method to switch, latency and worst case; torque and teleop on the Arm),
  *Cameras* (every frame the rig sends), *Log* (events, with their data), *Rig* (pace, transcript check, Gemma URL,
  pick budget, injected faults, new sim scene, demo run).

## What the page reads (the chain server's `/api/state`)

`stages[]` {id, label, backend, backends[{id, label, ready, needs}], status idle|active|ok|error, detail,
latency_ms, runs} · `phase` · `mode` · `chain` {instruction, planner, status, steps[{n, text, status, detail,
attempts}]} · `chat[]` {role operator|planner|robot|system, text, meta.ask} · `events[]` (plan tool calls for the
trail) · `watchdog` {task {prompt, skill, brick, goal, brick_xyz, goal_xyz}, ladder, attempts[], picked} ·
`live` {step, gripper, held, lift_mm, goal_dist_mm} · `world` (twin message v1, `twin/protocol.py`; colour
names are turned into rgb and chain IDs into tags for the scene) · `scene` (IDs for the example chips) ·
`frames` {name: rev} → `/api/frame/<name>` · `arm` · `config`.
It sends `/api/say`, `/api/audio` (16 kHz WAV), `/api/stop`, `/api/estop`, `/api/config`, `/api/reset`,
`/api/torque`, `/api/teleop`, the same requests as the server's own page (`chain.html`).

A runner other than the chain server works too if it answers the same `/api/state` (only `stages`, `phase` and
`world` are needed to show something) and the POSTs it wants to support.

## Files

`index.html` the page (no build, no dependencies besides Google Fonts) · `serve.py` static files + `/api`
pass-through, standard library only. The 3D scene is `../brickd/`, loaded with `?embed=1`: it then takes world messages
from the console (`postMessage`), hides its own wordmark and buttons, and passes esc and space to the console.
