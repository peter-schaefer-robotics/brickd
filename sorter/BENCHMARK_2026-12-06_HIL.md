# Grasp benchmark on the real arm, 2026-12-06 12:05–12:19

**Headline:** GRAB+ held all 3 bricks, including the two far ones at x ≈ 33 cm. s4, s4 v5 and s4 v5b each closed on nothing at the orange brick. Pi0.5 (Studio) never closed. Only 11 runs, and the bricks moved between runs: the only clear result is GRAB+ ahead.

## Setup

- **Policies.** Each was run through the lab's grasp test `~/smolvla_grasp_test.py`, from the rest pose: survey, top-camera detection, IK start over the brick, the policy's chunks, hold-still close, the script's verdict, the brick set down, park.

  | Policy | Checkpoint | Start |
  |---|---|---|
  | GRAB+ | `~/so101-models/grabplus_latest` = `sk1_grabplus_all_s4init_26k_step_10000` (PyTorch) | 5.5 cm over the brick top |
  | s4 | `peter_smolvla_sim_grasp_release_v4` | 5.5 cm over the brick top |
  | s4v5 | `peter_smolvla_sim_grasp_release_v5`: s4 + 150 more sim grasps over a wider area, step 4000 | 5.5 cm over the brick top |
  | s4v5b | `peter_smolvla_sim_grasp_release_v5b`: the same 150 grasps spread over the whole reach, step 4000 | 5.5 cm over the brick top |
  | Pi0.5 | Studio model `pi05_pathA_early_lora32` (real path-A data), served from Studio's container by `scripts/pi05_studio_policy.py`, run through `scripts/grasp_pi05.py` | its training starts: 5.5 cm high, 1.3 cm further out, gripper closed |

  Joint zero for the sim policies is tick 2047.
- **Bricks.** Three bricks lay on the table as we put them:
  - orange 2x2 at (24.9, −4.0) cm, inside the sim policies' zone (x 21–28, |y| ≤ 6.5);
  - green 2x4 at (33.2, 0.7) cm;
  - cyan 2x2 slope at (33.9, −7.5) cm (the detector calls it "blue 2x4").
- **Procedure.**
  - The runs were fully automatic, one policy after the other, each over the three bricks. Each run is one `~/grasp --trials 1 --no-rescue-close`.
  - `scripts/grasp_at.py` shows the grasp test only the run's brick, by colour, so all bricks stayed on the table.
  - The grasp test puts a held brick down near its spot, up to 1.5 cm off, and clips it into x 24–31 / |y| ≤ 5. A failed grasp can push a brick.
- **Verdict.** Automatic: the jaws shut and the gripper reads 6–25 after the lift (on a brick ~17, empty ~2), above 2.5 cm. We wanted no operator questions; there were no interventions.

## Results

| Policy | Held | Orange 2x2 | Green 2x4 | Cyan slope | Time to close | Chunk |
|---|---|---|---|---|---|---|
| **GRAB+** | **3/3** | ✓ at (24.9, −4.0) | ✓ at (33.2, 0.7) | ✓ at (33.9, −7.5) | 3.9 s | 0.54 s |
| s4 | 0/3 | ✗ closed empty, brick at (26.1, −4.8) | not found* | not found* | 3.9 s | 0.60 s |
| s4v5 | 0/1 | ✗ closed empty, brick at (19.8, −5.8) | – | – | 3.8 s | 0.64 s |
| s4v5b | 0/1 | ✗ closed empty, brick at (17.0, −6.4) | – | – | 3.8 s | 0.61 s |
| Pi0.5 | 0/3 | not run** | ✗ too high, brick at (27.1, 3.1) | start out of reach*** | – | 1.93 s |

How to read the marked cells:
- \* The brick was no longer within 4 cm of where it first lay; the colour search came later. This says nothing about s4.
- \*\* Stopped by the runner's 90 s limit while the Pi0.5 server was still loading (77–82 s). The arm had not started the grasp.
- \*\*\* Pi0.5's start, 1.3 cm further out, 5.5 cm high, for the slope at (29.8, −6.0) had a 22 mm IK error.
- "Too high" means it asked to close at 5.2 cm and never shut; the lowest point was 3.0 cm.

Further details:
- **Times**, means over the runs that got there:
  - start of the policy to the full close: 3.8–4.3 s;
  - to the lift (+2 cm): 4.3–5.7 s;
  - one run from rest to park: ~42 s.
- **Chunk latency:** the SmolVLAs needed 0.5–0.6 s per 50-step chunk on the XPU, Pi0.5 1.9 s. Its server measured 1.3 s alone; the GPU was 2–5× slower than at night for all models, as the accel session found.

## Caveats (read before quoting the numbers)

- **The order favours GRAB+.**
  - It ran first, with all bricks where they first lay.
  - Its own put-backs then moved the far bricks inwards: green 33.2 → 27.1, slope 33.9 → 29.8.
  - Each failed grasp pushed the orange brick further towards the base: 24.9 → 26.1 → 19.8 → 17.0.
  - So s4v5 and s4v5b grasped at x 17–20 cm, outside their training zone.
- **Few fair runs.** Of the 11 runs, 5 never became a fair grasp: s4 ×2 not found, Pi0.5 ×3. On the arm, Pi0.5 is effectively untested.
- **Tiny n.** With 1–3 runs per policy, only a large difference shows. GRAB+ 3/3 against 0/5 for the other SmolVLAs on fair runs is one; the rest is not.

## Context

| | GRAB+ | s4 | s4v5 | s4v5b |
|---|---|---|---|---|
| Real arm, today's run summaries (main session) | 67/109; zone 23/34; 2x2 41/55, 2x4 24/50 | 33/63; zone 23/28; 2x2 19/33, 2x4 12/27 | – | – |
| Sim grid, 108 trials (s4-retrain session) | – | 41 (38 %), placed 28, s4 zone 5/12 | 81 (75 %), placed 51, s4 zone 11/12 | 73 (68 %), placed 55, s4 zone 8/12 |

Further real-arm results for s4:
- **2026-12-05, 21:52–21:58:** 5/8, inside x 21–27.
- **Sort run 22:39–22:59:** 20/30 held, 14/17 in the zone.

## Recommendation

1. **Demo:** GRAB+ (PyTorch).
2. **To compare s4v5/v5b against GRAB+ fairly:**
   - one brick at a time on fixed spots inside x 21–28;
   - the brick re-laid by hand before each run;
   - policies alternating per spot.

   `scripts/policy_compare.py main` does this; `--auto` takes the script's verdict.
3. **Pi0.5:** start its server before the block (`python ~/pi05_studio_policy.py --selftest`, ~80 s), and test it at x ≤ 28. Its training starts lie further out than the sim policies'.

## Files

| Where | What |
|---|---|
| Laptop, `~/so101-data/grasp_tests/policy_compare_2026-12-06.csv` | the run log |
| Laptop, `~/so101-data/grasp_tests/policy_compare_2026-12-06_runs.csv` | per-run table with times, chunk latency, verdict and class |
| Laptop, `~/so101-data/grasp_tests/2026-12-06/<HHMMSS>_t1/` | steps and hand pictures of each run |
| `scripts/policy_compare.py` | the benchmark runner: blocks main, quick, table; `--auto`, `--by-policy`, `--skip-done` |
| `scripts/policy_compare_report.py` | the evaluation |
| `scripts/grasp_at.py` | targets one brick among several |
| `scripts/where_bricks.py` | where the bricks lie |
| `scripts/pi05_train_starts.py` | Pi0.5's start pose, measured on its training data |
| `VERGLEICH_GRAB_S4_PI05.md` | the full protocol, in German |
