# Design decisions

Each entry gives the decision, the reason and the evidence. Numbers come from runs on the real arm or on the Core Ultra laptop unless marked as simulation.



## Task success (25)
1. **Modular pipeline with a small learned skill, not one end-to-end VLA.** Camera + detector find the brick, IK carries, a small SmolVLA does only the last centimetres (grasp, release), scripted fallbacks. → A few hundred demos can't teach reliable target selection and long-horizon sorting; the hard, contact-rich part is where learning pays off. → Real arm, s4: 20/30 grasps, **20/20 grasped bricks sorted into the right plate** (2026-12-05 22:39–22:59). 
2. **Grasp skill trained in simulation only (MuJoCo SO-101 twin), deployed zero-shot on the real arm.** Wrist camera + joints, absolute joint targets, chunk 50 / execute 20. → No time/arm access to collect enough real demos; sim gives thousands of episodes with domain randomisation. → s4 worked on real bricks incl. unseen kinds; 1x2 and far bricks (x ≥ 30 cm, |y| > 7 cm) are the known weak spots.
3. **Real servo model in sim** (per-joint offset ±0.7–1.15°, backlash 0.1–0.4°, fitted to 68 real episodes). → Ideal servos made sim success look better than reality; a perfect policy lands 3.0 mm off instead of 8.7 mm. Every sim eval since uses it.
4. **Robustness by retry ladder + watchdog:** up to 3 tries per brick, rescue close, IK-teacher grasp after two learned misses, release falls back to scripted after 2 fails, operator asked last. → Moved objects and misses are recovered instead of ending the run.
5. **Inspection while holding the brick at a station:** side D415, 9 wrist rolls × 2 tilts, early exit on the first confident circle/cross or a PatchCore defect confirmed on a 2nd view; clean only if all views are clean. → A face the top camera can't see can carry the defect; early exit keeps cycle time down for defects.

## Intel tech integration (25)
6. **Each model on the device that suits it** (Core Ultra X9 388H: CPU, Arc B390 iGPU, NPU 5):
   - Brick detector YOLO11n-seg (fine-tuned on auto-labelled real frames, F1 0.97) → **OpenVINO on the NPU: 2.24 ms vs 39.1 ms CPU**, identical detections (measured 2026-12-05).
   - PatchCore anomaly model → **OpenVINO on the NPU: 33 ms vs 96 ms CPU** (needed a static batch-1 reshape to compile).
   - SmolVLA grasp policy → iGPU (PyTorch XPU bf16 today; OpenVINO IR ready, see BENCHMARKS.md).
   - Gemma 4 E4B planner → iGPU via llama.cpp Vulkan, **~21 tok/s, 8–10 s per plan**; only plans while the arm is idle, so it never competes with the policy. Also measured on OpenVINO Model Server (INT4): 6/6 valid plans, ~10 % faster decode, 8.2 vs 9.9 s per plan. We kept llama.cpp for the demo because it is the backend the whole chain was tested on, and Intel marks the INT4 build experimental ([experiment](experiments/2026-12-06-gemma-openvino-vs-llamacpp.md)).
   - Speech (Parakeet TDT 0.6B v3) → CPU.
7. **One heavy model on the iGPU at a time; always-on perception on the NPU.** → Keeps the policy's latency stable and frees the iGPU.

## System efficiency (25)
8. **Asynchronous loops:** control loop never blocks on perception or inspection; stale frames dropped. (TODO: confirm for the demo worker.)
9. **Measured latency budget:** 20 executed actions at 30 Hz = 667 ms per chunk available; policy must stay well under. 
10. **Small models on purpose:** YOLO11n (≈3 M params), SmolVLA ~450 M with frozen vision encoder, Gemma E4B Q4. → fits the laptop, no cloud at runtime. Heavy compute (data generation, training) ran on Modal/Colab, never on the robot laptop.

## Creativity & product thinking (25)
11. **Language front end that can't move the arm:** operator speaks ("sort by colour", "look for anomalies on B3, crosses to pink…"), Gemma emits a JSON plan, fixed logic validates it, only the validated plan runs. → Safety and predictability; the LLM never drives joints.
12. **"Try in sim, run in real" gate:** the digital twin rehearses each task from the tracked scene before the real arm moves (advisory mode). → Catches unreachable targets before they cost a real attempt. 
13. **Auto-labelled real data:** colour segmentation labelled 1547 real frames → fine-tuned detector beat open-vocabulary models (YOLOE, Grounding-DINO, OWLv2) at a fraction of the cost.
14. **One chain page for operator and debugging:** speech → plan → world → policy → watchdog → arm, with every model's latency visible.

15. **Tried Intel Physical AI Studio's SnapFlow distillation on our grasp policy, measured it, and kept the 10-step model.** We re-recorded s4's 600 training episodes in simulation, distilled a 1-step student with Studio (one L4, 42 min, about 6 USD in total) and exported it with the same inputs as s4. Offline, the student's actions are no closer to the 10-step model than simply running s4 with 1 step (mean error 0.083 vs 0.073 on 118 frames), and the sim grasp test (19/24 vs 16/24) is within noise. → On the robot s4 already takes 51 ms of a 667 ms chunk, so we kept the more accurate model. Details: `experiments/2026-12-06-snapflow-s4.md`.

## Lessons (good for Q&A)
- Video codec mismatch (yuv420p chroma subsampling) halved the saturation of a 1-px marker → policy failed closed-loop although it had learned the grasp. Eval inputs now go through the same codec as training.
- Top-camera homography fitted on brick blobs = a plane 1 cm above the table → systematic 1 cm error. One shared convention module now.
- Joint zero offsets differ between calibration files (up to 5° at the elbow ≈ 2 cm at the gripper).

