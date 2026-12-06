# Chain server API (real arm, Intel laptop)

The chain server (`src/chain/server.py`) runs on the Intel robot laptop as we unit `so101-chain`
(`bash ~/chain_restart.sh grabplus`). Everything below is plain HTTP + JSON with no auth. It is meant for the LAN /
Tailscale only.

| what | address |
|---|---|
| chain page + API | `http://localhost:18800` on the laptop, `http://<robot-laptop-ip>:18800` over Tailscale |
| chip telemetry only (no arm, no chain) | `python -m src.chain.chipstat --port 18805` serves the same `GET /api/chip` |
| twin console (kiosk) | `:18801`, a separate app that reads this API |

Conventions: JSON bodies, `Content-Type` not checked. Errors come back as `{"error": "..."}`. `409` means the arm is
busy (press Stop first). `202` means the request was accepted and runs in the background; watch `/api/state` for the
result.

---

## Thermals, power, chip use: `GET /api/chip`

One snapshot of what uses which part of the Core Ultra X9 388H (Panther Lake): CPU (P / E / LP-E cores), the Xe iGPU,
the NPU, power, temperatures, fans, battery and memory, plus per-model timings recorded by the chain itself. Every
value is read from `/proc` and `/sys` (no extra packages). A part that can't be read is `null` or missing. Sampling
period ~1 s (`period_s`); deltas are over the last period, and component rates are over the last 10 s. Polling once
per second is plenty.

```bash
curl -s localhost:18800/api/chip | jq '.thermal, .power_w'
```

### Top level

| key | type | meaning |
|---|---|---|
| `t` | float | unix time of the snapshot |
| `period_s` | float | sampling period the deltas cover |
| `cpu` | object | CPU load, see below |
| `gpu` | object | iGPU load per GT and per process |
| `npu` | object | NPU load |
| `power_w` | object | watts per RAPL zone |
| `thermal` | object | temperatures and fans |
| `battery` | object | battery and AC |
| `cpu_clock_mhz_by_core_type` | object | current mean clock per core type, e.g. `{"P": 2051, "E": 2338, "LP-E": 2500}` |
| `memory` | object | `total_gib`, `used_gib`, `swap_used_gib` |
| `components` | list | per model / stage timings measured by the chain |

### `thermal`

```json
"thermal": {
  "package_c": 76.0,                 // CPU package temperature (coretemp "Package id 0")
  "cores_max_c": 76.0,               // hottest core
  "cores_mean_c": 64.1,              // mean over cores
  "sensors_c": {                     // every hwmon sensor, by label
    "Package id 0": 76.0, "Core 0": 76.0, "Core 4": 61.0, "...": 0,
    "nvme: Composite": 37.9, "iwlwifi_1 temp1": 53.0, "acpitz temp1": 26.8
  },
  "zones_c": {                       // every ACPI thermal zone: "<type> (<zone>)"
    "x86_pkg_temp (thermal_zone13)": 66.0, "TCPU (thermal_zone9)": 66.0, "SEN1 (thermal_zone2)": 71.0, "...": 0
  },
  "fans_rpm": {"acpi_fan fan1": 5067, "hp fan1": 0, "hp fan2": 0}
}
```

For a UI: `package_c` is the headline number. `cores_max_c` and `cores_mean_c` show the spread, and `fans_rpm` shows
how hard cooling works. The package throttles near 100 °C; 75–85 °C under the demo load is normal.

### `power_w` (RAPL, watts averaged over `period_s`)

```json
"power_w": {
  "package-0": 22.57,                          // whole SoC package: CPU + GPU + NPU + uncore
  "core": 7.23,                                // CPU cores only
  "dram": 1.3,                                 // memory
  "psys": 42.59,                               // whole platform (SoC + rest of the board) when the firmware exposes it
  "package minus cores (GPU, NPU, uncore)": 15.34
}
```

### `battery`

```json
"battery": {"BAT0": {"status": "Full", "capacity_pct": 100, "power_w": 8.72}, "ac_online": true}
```

### `cpu`

```json
"cpu": {
  "total_pct": 14.6,
  "by_core_type": {"P": {"cores": 4, "mean_pct": 20.2}, "E": {"cores": 8, "mean_pct": 10.6}, "LP-E": {"cores": 4, "mean_pct": 17.1}},
  "per_core_pct": {"0": 21.9, "1": 12.3, "...": 0},
  "processes": [                                   // processes of interest, % of ONE core (can exceed 100)
    {"pid": 3245666, "name": "chain server (sort rig, policy, tracker, inspection)", "cpu_pct_of_one_core": 103.6},
    {"pid": 2835690, "name": "kiosk browser", "cpu_pct_of_one_core": 59.1}
  ],
  "chain_threads_pct_of_one_core": {               // inside the chain process, by thread name
    "topcam-reader": 35.1, "live-frames": 30.7, "fits": 14.0, "python (native)": 9.7, "chipstat": 5.3,
    "Thread-1 (_read_hand)": 2.6, "MainThread": 1.8, "twin-feed": 0.9, "sort-demo": 0.9
  }
}
```

Core types are grouped by max clock: P = performance, E = efficient, LP-E = low-power island.

### `gpu` (Xe iGPU, xe driver)

```json
"gpu": {
  "gts": {
    "render+compute": {"busy_pct": 88.5, "clock_mhz": 2050},   // gt0: 3D + compute (policy, PatchCore, browser 3D)
    "media": {"busy_pct": 5.3, "clock_mhz": 600}               // gt1: video encode/decode
  },
  "processes": [                                               // per process: % of each engine class + shared memory
    {"pid": 2835690, "name": "kiosk browser", "engines_pct": {"render": 51.6}, "shared_mem_mib": 763.8},
    {"pid": 3245666, "name": "chain server (sort rig, policy, tracker, inspection)", "engines_pct": {"compute": 12.0}, "shared_mem_mib": 1142.2}
  ]
}
```

Engine classes: `render`, `compute`, `copy`, `video`, `video-enhance` (from DRM fdinfo cycle counters). `busy_pct` is
from GT idle residency, so it includes all clients.

### `npu`

```json
"npu": {"busy_pct": 0.3, "clock_mhz": 0, "max_clock_mhz": 2050, "memory_mib": 106.6,
        "processes": [{"pid": 3245666, "name": "chain server (sort rig, policy, tracker, inspection)"}]}
```

The NPU runs short bursts (the YOLO models take a few ms each). Over 1 s `busy_pct` is low; `components` shows what
runs there.

### `components` (timed by the chain around every model call)

```json
{"name": "grasp policy (GRAB+, SmolVLA)", "device": "GPU (OpenVINO)",
 "calls_per_s": 1.5, "mean_ms": 118.0, "last_ms": 112.4, "last_s_ago": 0.1,
 "busy_ms_per_s": 177.0, "device_share_pct": 17.7}       // example values during a grasp
```

| field | meaning |
|---|---|
| `calls_per_s` | calls in the last 10 s / 10 |
| `mean_ms`, `last_ms` | latency |
| `last_s_ago` | seconds since the last call (stale components keep their numbers) |
| `busy_ms_per_s` | ms of work per second = how much of its device it occupies |
| `device_share_pct` | `busy_ms_per_s` as % of one device-second (not capped: parallel calls can exceed 100) |

Components currently reported:

| name | device |
|---|---|
| grasp policy (GRAB+, SmolVLA) | GPU (OpenVINO, f16 fixed IR) |
| anomaly model (PatchCore) | GPU (OpenVINO) |
| brick segmentation (YOLO11n-seg) | NPU (OpenVINO) |
| mark classifier (YOLO11n-cls) | NPU (OpenVINO) |
| speech-to-text (Parakeet TDT 0.6B) | CPU (onnxruntime) |
| overhead camera (1080p resize, depth align) | CPU |
| brick detector (every frame, chain) | CPU |
| 3D tracker (box fits, depth, textures) | CPU |
| live video (JPEG encode) | CPU |

---

## Everything else

### GET

| path | returns |
|---|---|
| `/` | the chain page (`chain.html`) |
| `/api/state` | the whole UI state (below). `?after=<rev>` returns `204` if nothing changed since that `rev`, so poll with it |
| `/api/frame/<name>` | JPEG of a live picture (names below); `404` if it doesn't exist yet. Its revision is `state.frames[name]` |
| `/api/chip` | chip telemetry (above) |
| `/api/tts?text=...` | the sentence as WAV (Kokoro TTS, max 400 chars); `501` if not installed |
| `/api/rehearsal`, `/api/rehearsal/<id>`, `.../frame/<i>`, `.../sheet` | twin rehearsal attempts (only rigs with fusion; the sort rig answers `404`) |
| `/api/session.jsonl` | this session's event log (NDJSON) |

### `/api/state` keys

`rev` (increments on every change), `phase` (`idle` / `planning` / `running` / `asking` / `loading`), `mode`, `session`,
`stages` (pipeline stages with their backends), `chat` (`[{clock, role, text, meta}]`, roles operator / planner / robot
/ system), `chain` (the current instruction: `instruction`, `planner`, `steps[{n, text, status, detail, attempts}]`,
`status`), `watchdog`, `live` (`step`, `gripper`, `held`, `lift_mm`, `goal_dist_mm`), `world` (raw tracker world:
`bricks[{id, name, kind, color_name, pos[x,y,z] m, quat, yaw_rad, held, in_plate, tracker, px}]`, `bins[{name,
color_name, pos, radius}]`, `t`), `scene` (the planner's view: `bricks[{id "B12", color, kind, in_goal, pickable}]`,
`goals[{id "G1", color}]`), `frames` (`{name: rev}`), `arm`, `layout`, `rehearsal`, `gate`, `config`, `events` (last
160 `{t, stage, kind, text, data}`).

Frame names: `top` (overhead live), `wrist` (hand camera live), `overlay` (planner picture with B#/G# labels),
`fits` (3D box fits), `depth`, `textures` (brick face textures), `p_inspect` (the picture the inspection models just
judged + their answer), `p_hand`, `inspect` / `insp_cam` / `insp_crop` / `insp_cut` (inspection card: camera, crop,
background removed), `inspect_best` (filtered best evidence), `inspect_sheet`, `recal` (camera recalibration
before/after).

### POST

| path | body | effect |
|---|---|---|
| `/api/say` | `{"text": "sort the bricks by defects", "source": "typed"}` | an instruction (or the answer to an open question). Sorts go to the deterministic auto-sort, the rest to Gemma. `409` while busy |
| `/api/audio` | raw WAV bytes | speech -> Parakeet -> same as `/api/say` |
| `/api/stop` | `{}` | ends the current task. The arm stops and parks, the chain stays up, an open question is dropped |
| `/api/estop` | `{}` | emergency stop: torque off |
| `/api/autosort` | `{"by": "class"\|"colour", "map": {"circle": "cyan", ...}, "keep": true}` | starts the auto-sort. Default class map: clean -> green, cross -> purple (pink plate), circle / defect / uncertain -> blue (cyan plate) |
| `/api/recalibrate` | `{}` or `{"force": true}` | re-bases the overhead camera after a knock, live (no restart). `409` while the arm works, `422` if the camera points off the table, "nothing to do" under 3 px |
| `/api/separate` | `{"cluster": n}` or `{}` | pushes touching bricks apart |
| `/api/aim` | `{"brick": "B3"}` | moves the gripper over a brick (calibration check), idle only |
| `/api/teleop` | `{"on": true}` | leader-arm teleop on/off |
| `/api/torque` | `{"on": false, "force": false}` | arm torque |
| `/api/config` | `{"stage": "policy", "backend": "sort:grabplus"}`, `{"residual": {"gain": 0}}`, `{"fault": "miss"}`, ... | switches a stage backend (e.g. the grasp policy) or changes settings |
| `/api/reset` | `{"seed": 3, "count": 4}` | sim rigs only: a new scene |
| `/api/rehearsal` | `{"approve": true, "id": n}` or settings | twin rehearsal (fusion rigs only) |

### Examples

```bash
# poll state without re-downloading when nothing changed
rev=0; while :; do r=$(curl -s -w '%{http_code}' -o /tmp/s.json "localhost:18800/api/state?after=$rev");
  [ "$r" = 200 ] && rev=$(jq .rev /tmp/s.json) && jq -r .phase /tmp/s.json; sleep 0.5; done

# thermals + power for a dashboard tile
curl -s localhost:18800/api/chip | jq '{pkg: .thermal.package_c, fan: .thermal.fans_rpm, W: .power_w["package-0"],
  gpu: .gpu.gts["render+compute"].busy_pct, npu: .npu.busy_pct}'

# which model sits on which device right now
curl -s localhost:18800/api/chip | jq -r '.components[] | "\(.device)\t\(.name)\t\(.mean_ms) ms\t\(.device_share_pct)%"'

# start the defect sort, stop it
curl -s -X POST localhost:18800/api/say -d '{"text": "sort the bricks by defects"}'
curl -s -X POST localhost:18800/api/stop -d '{}'
```
