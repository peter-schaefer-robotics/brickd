# OpenVINO speed-ups per pipeline model on the Intel laptop (2026-12-05)

Research for the live demo on 2026-12-06. Web research plus five short CPU/NPU probes on `intelhack-robot` (no iGPU work: the Studio container was recording). Nothing was installed into existing environments; nothing is left running.

Every number is tagged **[measured]** (by me today, command given), **[cited]** (source in brackets, list at the end) or **[estimated]** (reasoning given). Numbers from the team's notes are tagged **[team notes]**.

## Short answer

1. **Move the brick detector to the NPU now.** The existing YOLO11n-seg IR runs there unchanged at **2.2 ms per inference [measured]** against 39 ms on 4 CPU threads [measured], with the same detections. No INT8 export is needed.
2. **Pi0.5 does not need OpenVINO for the demo.** Intel measured stock PyTorch XPU at 294 ms per chunk and others measured OpenVINO FP16 at 258 ms on the same Arc B390 [cited]. That is about 1.1× apart, and both are far below 800 ms. The open question is our own XPU timing, which could not be measured today.
3. **Gemma 4 E4B stays on llama.cpp Vulkan.** OpenVINO GenAI supports it on CPU and iGPU with image input and tool parsers, but no source shows a speed gain over Vulkan on this iGPU, and the E4B vision build is not supported on the NPU.
4. **"Parakeet 3.1 0.8B" does not exist.** The model is `nvidia/parakeet-tdt-0.6b-v3` (600 M parameters, 25 European languages including German). It runs fast enough on the CPU through ONNX.
5. **One iGPU, one heavy model at a time.** Pi0.5 gets the iGPU while the arm moves; Gemma plans only while the arm is idle; detector, PatchCore and speech go to NPU and CPU.

## Hardware as OpenVINO sees it

| Item | Value |
|---|---|
| OpenVINO | 2026.5.0-23836, devices `['CPU', 'GPU', 'NPU']` [measured] |
| CPU | Core Ultra X9 388H; capabilities BF16, FP32, FP16, INT8 [measured] |
| GPU | `Intel(R) Graphics [0xb080] (iGPU)`, FP32/FP16/BF16/INT8, total memory 61.4 GB shared [measured] |
| NPU | `Intel(R) AI Boost`, architecture 5010 (NPU 5), FP16 and INT8 only, max 2050 MHz [measured]; 50 TOPS [cited: Intel spec] |
| Power | `powerprofilesctl` = performance, RAPL short-term limit 65 W [measured]. The AC node `/sys/class/power_supply/A*/online` read **0** at 17:53: check that the laptop is on mains before the demo, since I did not confirm what that node covers |
| Packages | `openvino-genai`, `openvino-tokenizers`, `optimum-intel`, `physicalai`, `nncf`, `onnx` are **not** in `~/lerobot-env`; `nncf 3.5.0` and `onnx 1.23.2` are in `~/anomalib-env` [measured] |

Command for the device query: `~/lerobot-env/bin/python -c "import openvino as ov; c=ov.Core(); print(c.available_devices)"` plus `c.get_property(dev, name)`.

## Probes I ran (CPU and NPU only)

All through `systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 nice -n 19 ~/lerobot-env/bin/python …`, at most 12 s of inference each, load 1.4–2.1 and 54 GB available before each run. Scripts: `~/so101-ovbench/ov_probe.py` (compile, 5 warm-up runs, then timed runs on random input; CPU limited to 4 threads) and `~/so101-ovbench/ov_parity.py`.

| Model | Device | Compile | Median | p90 | Runs |
|---|---|---|---|---|---|
| YOLO11n-seg real, FP IR, 1×3×640×640 (`/tmp/brickseg_test/best_openvino_model/best.xml`) | CPU, 4 threads | 0.14 s | 39.1 ms | 48.7 ms | 300 |
| same | NPU | 1.24 s | **2.24 ms** | 3.07 ms | 300 |
| PatchCore v1, batch fixed to 1, 1×3×256×256 | CPU, 4 threads | 0.17 s | 96.3 ms | 122.5 ms | 82 |
| same | NPU | 2.61 s | **33.1 ms** | 33.5 ms | 243 |

- These are network times only. Letterboxing, NMS and mask assembly are not included.
- **Detector parity CPU vs NPU** on a real 1280×720 frame (`/tmp/brickseg_test/out/frames/ep102_f00234.jpg`): 52 anchors above 0.3 on both devices, the same 52, class agreement 100 %, largest box difference 0.22 px, largest score difference 0.006 [measured].
- **PatchCore with its exported dynamic batch does not compile on the NPU**: `LLVM ERROR: Failed to infer result type(s): "IE.Interpolate" … tensor<?x1024x16x16xf32>` [measured]. With `model.reshape({'input': [1,3,256,256]})` it compiles and runs. I did not compare its anomaly scores between CPU and NPU.

## 1. Pi0.5 (most important)

| Field | Finding |
|---|---|
| Today | PyTorch XPU bf16. Speed on this laptop unmeasured; 2.3 s on a Radeon 860M, 457 ms on an L4 [team notes] |
| Export routes | (a) Intel's `physicalai`: `physicalai export --ckpt_path <path> --backend openvino --output_dir pi05_ov`, or `Pi05(pretrained_name_or_path=…).to_openvino(…)`; run with `InferenceModel(dir, device="GPU")` [cited: Intel OEP article, OpenVINO/pi05-libero-fp16-ov]. Whether it accepts our LeRobot 0.7 `pi05` checkpoint is **not confirmed**; all CLI examples I found use Lightning `.ckpt` files. (b) `ov.convert_model` on a sampler wrapper, as Peter did for SmolVLA. (c) Reference IRs to copy the layout from: `OpenVINO/pi05-libero-fp16-ov`, `OpenVINO/pi05-snapflow-libero-int4-ov`, Nota AI's gated repo |
| Devices | iGPU (whole policy). NPU only for the action expert in a split export; CPU is far too slow |
| Precision | FP16 is the validated one. INT4/INT8 weight compression for Pi0.5 exists in NNCF since 2026.2 [cited: release notes]; no latency or accuracy figure found for it |
| Latency, same iGPU (Arc B390, Core Ultra X7 358H) | PyTorch 2.12 XPU, 3 cameras 224², 10 steps: **294 ms** at 40 W [cited: Intel OEP]. OpenVINO 2026.4 FP16 iGPU, 968 prefix tokens, 10 steps: **258 ms** per chunk including pre/post-processing [cited: Nota AI card]. Split iGPU + NPU: 402 ms. One-step distilled: 175 ms; with token pruning: 117 ms [cited: Nota AI card] |
| Expected here | **250–350 ms per chunk with either runtime when the iGPU is free [estimated]**: same iGPU, same token count (3 × 256 image tokens + 200 language tokens), same 10 steps. OpenVINO over PyTorch XPU ≈ 1.1× [estimated from the two cited figures, which come from different setups]. On battery, hot, or while Studio encodes video, expect more; I have no figure for that |
| CPU for reference | 6,650 ms per chunk on a Xeon through OpenVINO, 1.2× over eager PyTorch [cited: ExecuTorch issue 24325] |
| Memory | About 9–10 GB of shared RAM as bf16/FP16 [estimated from the 9.35 GB checkpoint]; INT4 about 2.5–3 GB [estimated: 3.6 B weights at ~0.5 byte plus uncompressed parts] |
| Known blockers | In-graph random noise came out biased through the ONNX frontend (fix: pass `noise` as an input; LIBERO success 83.5 % → 92.0 % for the distilled model). SDPA fusion gave wrong prefix output on GPU in 2026.4 (fix: `GPU_ENABLE_SDPA_OPTIMIZATION=NO`). No bf16 ops in the graph [all cited: Nota AI card]. GPU f16 gives wrong results for the SmolVLA prefix on Panther Lake, open bug [cited: openvino issue 40374]: check GPU output against CPU f32 before trusting any VLA export. Static shapes only. PaliGemma weights fall under the Gemma terms |
| Smallest confirming test | When the laptop is free: time 5 chunks of the existing PyTorch XPU policy (`so101_real_deploy.py` policy wrapper, checkpoint `003939`). If that is under ~500 ms, stop there |

The large gains in the cited table (175 ms, 117 ms) come from one-step distillation and token pruning, which need retraining. They are not available for tomorrow.

## 2. SmolVLA

| Field | Finding |
|---|---|
| Today | PyTorch XPU bf16, ~175 ms per chunk on this laptop [team notes] |
| Export route | `ov.convert_model` with static shapes, 10 flow steps unrolled, FP16 weights (Peter's `src/sorter/modal_export.py`, checked against PyTorch on CPU). Intel also publishes `OpenVINO/smolvla-libero-{fp16,bf16,w8a16}-ov` |
| Devices | iGPU; NPU when split into static graphs |
| Latency | iGPU FP16: **124.6 ms** per chunk on a Core Ultra X7 358H; CPU FP16 1,991 ms; whole graph with dynamic shapes failed to compile on the NPU [cited: Catnip-harvest repo]. NPU with three static graphs (vision, prefix, one denoise step): 138 ms FP16, 108 ms with int8 vision and int8 denoise weights, on a Core Ultra 7 355 [cited: chalkp repo]. Xeon CPU: 1,140 ms [cited: ExecuTorch issue] |
| Speed-up vs today | About 1.4× on the iGPU (175 → ~125 ms) [estimated from our measurement and the cited figure] |
| Memory | FP32 1,586 MB, FP16 800 MB, INT8 409 MB [cited: Catnip-harvest repo] |
| Blockers | GPU with `INFERENCE_PRECISION_HINT=f16` gives wrong prefix output on Panther Lake (max relative error 1.70; GPU f32 and NPU f16 are correct), OpenVINO 2026.4.1, no maintainer reply [cited: issue 40374]. Not tested on 2026.5. Peter's whole-graph IR on the NPU is unverified |
| Smallest test | `python -m src.sorter.bench --ir <model.xml> --devices CPU,NPU` on Peter's IR, then GPU f16 vs GPU f32 vs CPU output on one observation when the iGPU is free |

## 3. Gemma 4 E4B

| Field | Finding |
|---|---|
| Today | GGUF Q4_0 + mmproj via llama.cpp Vulkan, never timed here; 30–100 s per plan on another machine's CPU [team notes] |
| OpenVINO route | Pre-converted: `OpenVINO/gemma-4-E4B-it-int4-ov` (INT4_ASYM, group 128, ratio 1.0; needs OpenVINO ≥ 2026.4, Optimum Intel ≥ 2.2; card says "experimental, not fully validated") and `-int8-ov`, `-fp16-ov` [cited: HF cards]. Intel's `open-edge-platform/gemma-4-e4b-it-int4-ov-dls` is 6.09 GB and uses `openvino_genai.VLMPipeline(dir, "GPU")` with images [cited] |
| Gemma 4 support | Yes: E2B and E4B on CPU and GPU since 2026.2, including VLM support [cited: release notes] |
| Image input | Yes, through `VLMPipeline` or Optimum `OVModelForVisualCausalLM` [cited: HF cards] |
| Tool calling, chat template | Tool parsers for Gemma 4 added in 2026.2; `apply_chat_template(…, tools=…)` exists [cited: release notes, genai issue 5148]. Risks: known issue 191107 (updated Gemma 4 template fails in the Minja engine, 2026.3) and a tool-template bug filed against 2026.5 for another model [cited]. **I found no end-to-end example of Gemma 4 E4B + image + tools in OpenVINO GenAI.** OpenVINO Model Server offers an OpenAI-compatible endpoint with `tools` and `image_url`, which would fit our `gemma.py` client [cited: HF card] |
| NPU | Intel's E4B vision build: "NPU is not supported" [cited: open-edge-platform card]. Release notes mention NPU improvements for Gemma4-E2B/E4B text generation (2026.4). NPU needs symmetric INT4 weights; OpenVINO publishes such a build only for E2B (`gemma-4-E2B-it-int4-cw-ov`). Community E4B-on-NPU projects bypass the GenAI pipelines with hand-written code [cited]. Not realistic for tomorrow |
| Speed | No E4B figure on the Arc B390 found for either runtime. Nearby data: llama.cpp Vulkan on the B390 gives 625 tok/s prompt and 33 tok/s generation for a model with 3 B active parameters [cited: grigio.org]; E4B Q4_0 at 19.1 tok/s generation and ~700 tok/s prompt on an unnamed Intel iGPU [cited: inferzero]; OpenVINO int8 E4B at ~8 tok/s on unnamed hardware [cited: NoLlama] |
| Expected here | **5–15 s per plan on the iGPU with llama.cpp Vulkan [estimated]**: ~2,000 prompt tokens at ~600 tok/s ≈ 3–4 s, plus 100–300 generated tokens at 20–30 tok/s ≈ 4–12 s, over one or two tool rounds. OpenVINO GenAI on the iGPU: same order of magnitude; which is faster is unknown |
| Memory | Q4_0 4.6 GB + mmproj 0.56 GB [team notes]; OpenVINO INT4 6.09 GB [cited] |
| Smallest test | When free: `bash so101-lab/scripts/gemma_server_intel.sh start`, one plan from `python -m src.orchestrator`, read tok/s from the server log |

Side note: OpenVINO GenAI 2026.5 added audio input for Gemma 4 [cited: release notes]. Gemma could in principle take the spoken command directly. Untested; not for tomorrow.

## 4. Speech-to-text: Parakeet

| Field | Finding |
|---|---|
| Exact model | **`nvidia/parakeet-tdt-0.6b-v3`**: 600 M parameters, FastConformer encoder + TDT decoder, 25 European languages with automatic detection (German and English included), CC-BY-4.0, 16 kHz mono; German WER 5.04 % on FLEURS [cited: model card] |
| "Parakeet 3.1 0.8B" | **No such model.** The 15 Parakeet repos under `nvidia/` are 110 M, 120 M, 0.6 B or 1.1 B; none is v3.1 or 0.8 B [measured: HF API listing today]. Closest: `parakeet-tdt-0.6b-v3`. Newer relatives: `nvidia/parakeet-unified-en-0.6b` (April 2026, English) and `nvidia/nemotron-3.5-asr-streaming-0.6b` (May 2026, streaming, 40 locales, chunks 80 ms–1.12 s) [cited] |
| Export | ONNX exists: `istupakov/parakeet-tdt-0.6b-v3-onnx` (used by the `onnx-asr` package) and sherpa-onnx builds [cited]. No official OpenVINO IR, none in the `OpenVINO/` HF org [measured: API listing]. Not supported by OpenVINO GenAI's ASR pipeline (release notes list Whisper, Qwen3-ASR, Fun-ASR, SenseVoice) [cited] |
| CPU | 10 s of audio in 978 ms with INT8 on a Core Ultra 7 265K [cited: cibernox repo]; other CPU reports: real-time factor 0.03–0.25 [cited: HF cards, sherpa docs] |
| NPU | Works through static-length encoder buckets (5 s, 20 s): 10 s of audio in **204 ms**, 4.2 J against 44.6 J on CPU, on a Core Ultra 7 265K; first start downloads 3.2 GB and compiles for 60–90 s; ships as a Docker image [cited: cibernox repo]. No figure for NPU 5 |
| iGPU | Possible, not needed |
| Streaming | Not in the ONNX/NPU routes (whole utterance). NeMo has a chunked script. Fine for push-to-talk |
| Expected here | A 5 s command in about 0.3–0.6 s on 4 CPU threads [estimated from the cited CPU figures] |
| Fallback: Whisper | `openvino_genai.WhisperPipeline(dir, "NPU")`, no NPU-specific changes; `OpenVINO/whisper-large-v3-turbo-{fp16,int8,int4}-ov` exist [cited, measured: API listing]. large-v3-turbo on an unnamed NPU: 11 s clip in 1,479 ms (2,111 ms on CPU); cold compile ~60 s without `CACHE_DIR`; base.en int8 on NPU: 10.4 s clip in 210 ms [cited]. One model card reports an NPU hang with the int8 turbo IR [cited] |
| Smallest test | New venv under `~/so101-ovbench/`, `pip install onnx-asr onnxruntime`, int8 model, transcribe one recorded WAV on CPU. Download size not checked today |

## 5. YOLO11n-seg brick detector

| Field | Finding |
|---|---|
| Today | OpenVINO CPU: 31 ms per frame whole pipeline [team notes]; 39.1 ms network only on 4 low-priority threads [measured] |
| NPU, existing FP IR | **2.24 ms median, 3.07 ms p90, compile 1.2 s, detections identical to CPU [measured]**. About 17× on the network time. Whole pipeline through Ultralytics (`device="intel:npu"`): about 8–13 ms per frame [estimated from cited 10.8 ms for yolo11n-seg on NPU, Core Ultra X7 358H, ultralytics/inference PR 565] |
| INT8 | Not needed. Cited for yolo11n-seg on the same NPU: FP32 7.8 ms, INT8 7.9 ms end to end (Rust client). INT8 only helps the NPU when exported with `device="intel:npu"` (symmetric preset): yolo26n-seg 3.07 → 1.98 ms, mask mAP 0.373 → 0.365 [cited: ultralytics PR 27128] |
| iGPU | Cited 5.4–7.7 ms for yolo11n-seg end to end. Not recommended: it would compete with Pi0.5 |
| Blockers | None found. Static 640×640 input already. Laptop Ultralytics is 8.4.227; I did not run the Ultralytics `intel:npu` path itself, only raw OpenVINO |
| Smallest test | Done for the network. Remaining: `YOLO('best_openvino_model').predict(frame, device='intel:npu')` on the 309 test frames and compare with the CPU result |

## 6. YOLOE (11s / 26l)

| Field | Finding |
|---|---|
| Today | 0.14–0.5 s per frame; OpenVINO export of the visual-prompt variant failed [team notes] |
| Export route | Prompts must be baked in before export. Text: `set_classes(names, get_text_pe(names))`, then `export(format="openvino")`. Visual: `save_prompt_embeddings("x.npz")` → fresh model → `load_prompt_embeddings("x.npz")` → export; or run one PyTorch prediction with `refer_image` first. The exported graph takes only an image [cited: Ultralytics YOLOE docs]. The failed export called the visual-prompt predictor directly, which this route avoids. Fused or fine-tuned checkpoints refuse visual prompts [cited: PRs 26920, 26856] |
| Devices | After baking it is a plain YOLO seg graph, so CPU, iGPU, NPU [estimated: same op set as the detector that ran on the NPU today] |
| Expected | 26l-seg class on the NPU: about 7–11 ms network time at 640 [estimated from cited yolo26l-seg INT8 NPU 6.99–10.78 ms, PR 27128]; at 960 about 2.25× that (pixel count). 11s-seg lower |
| Value | Low: the fine-tuned YOLO11n scores F1 0.97 against 0.81–0.92 for YOLOE [team notes] |
| Smallest test | Export 11s with baked text classes on another machine, then `ov_probe.py <xml> NPU` |

## 7. Anomalib PatchCore

| Field | Finding |
|---|---|
| Today | OpenVINO export exists (116 MB), parked |
| NPU | **33.1 ms per crop, 96.3 ms on 4 CPU threads [measured]**, only after fixing the batch to 1; the dynamic-batch IR aborts NPU compilation [measured]. Scores on NPU vs CPU not compared |
| Blocker | `anomalib`'s inferencer loads the IR as exported (dynamic batch), so the NPU needs a `reshape` or a static re-export |
| Smallest test | Run 20 saved crops through CPU and NPU with batch 1 and compare the scores against the thresholds in `calibration.json` |

## 8. Text-to-speech

| Field | Finding |
|---|---|
| Kokoro via OpenVINO | `Text2SpeechPipeline` supports Kokoro since 2026.3, NPU since 2026.4; 2026.5 removed a workaround that kept part of it on the CPU and added `CACHE_DIR` [cited: release notes]. Models `OpenVINO/Kokoro-82M-{int8,fp16}-ov`; the card's sample uses Optimum Intel plus `kokoro` and `misaki[en]` [cited]. Speed: 3.66× real time on a Core Ultra 7 258V, device not stated [cited: OVMS docs]; community: 4.7× on CPU, 1.0× on the iGPU, about 6× on the NPU [cited] |
| Piper | ONNX Runtime on CPU, no OpenVINO needed; real-time factor 0.034, about 29× real time, CPU not named [cited: Applied Sciences paper] |
| Verdict | CPU is enough; OpenVINO buys nothing the demo needs. Keep TTS off the iGPU (Kokoro is slower there). From memory, not checked today: Kokoro has no German voice, Piper has several |

## Sharing one iGPU

- **Memory is not the limit.** Pi0.5 ~10 GB + Gemma ~5–6 GB + small models, against 61 GB total and 54 GB available [measured]. [estimated total under 20 GB]
- **Time is the limit.** Concurrent models on the iGPU take turns. OpenVINO's guidance is one inference at a time per device for low latency, and separate devices for simultaneous models; `MODEL_PRIORITY` and `GPU_QUEUE_PRIORITY` exist, but I found no evidence that they pre-empt a running LLM decode [cited: OpenVINO GPU and latency docs]. They also do not apply across runtimes (PyTorch XPU, llama.cpp Vulkan, MuJoCo's GL renderer and Studio's video encoding are separate clients).
- **Our own evidence:** on the Radeon laptop Pi0.5 went from ~2.1 s to 5.6–6.6 s per chunk when another model used the GPU [team notes]. Expect a similar 2–3× here if Gemma generates while Pi0.5 infers [estimated].
- **Budget:** 25 executed actions at 30 Hz give 833 ms per chunk. Pi0.5 alone is estimated at 250–350 ms, so it holds only while nothing else heavy is on the iGPU.
- **Not measured:** the load from Studio's QSV encoding and from the MuJoCo re-render on the iGPU.

## Recommended device assignment for the demo

| Device | Runs | Why |
|---|---|---|
| iGPU | Pi0.5 (PyTorch XPU bf16, as today) while the arm moves; Gemma (llama.cpp Vulkan) only while the arm is idle; MuJoCo re-render | Only device fast enough for both; they must not overlap |
| NPU | Brick detector continuously (2.2 ms); PatchCore on demand (33 ms, batch 1); Whisper fallback if Parakeet fails | Measured, frees CPU and iGPU; at 30 Hz the detector uses about 7 % of NPU time [estimated: 2.24 ms × 30] |
| CPU | Parakeet (ONNX int8), Piper or Kokoro, control loop, tracker, orchestrator logic | Short, event-driven jobs |

This differs from Peter's `DECISIONS.md` in two points: the orchestrator LLM cannot go to the NPU as planned (E4B vision build unsupported there), and the detector needs no INT8.

## Top 3, ordered by benefit per hour

1. **Detector on the NPU (~15 min).** Compile the existing IR with device `NPU` (raw OpenVINO, or Ultralytics `device="intel:npu"`). Measured 17× on network time, no export, removes a 30 Hz CPU load.
2. **Time Pi0.5 on XPU and Gemma on Vulkan, alone and together (~30 min, needs the laptop free).** These two numbers decide whether anything else is needed. If Pi0.5 is under ~500 ms alone, gate Gemma to idle phases and skip the OpenVINO export.
3. **Speech on CPU (~1 h).** Parakeet v3 ONNX int8 through `onnx-asr` in a new venv, Piper for output; Whisper on the NPU via `openvino-genai` as the fallback.

Not before the demo: OpenVINO export of Pi0.5 (about 1.1×, several known correctness traps), Gemma on OpenVINO GenAI (unknown gain, template risk), SmolVLA on OpenVINO (1.4×, open GPU f16 bug).

## To measure when the laptop is free (iGPU)

- Pi0.5 `003939` ms per chunk on PyTorch XPU, alone and with Gemma generating.
- Gemma 4 E4B Q4_0 through llama.cpp Vulkan: prompt and generation tok/s, seconds per plan.
- SmolVLA IR on GPU f16 vs f32 vs CPU: output parity and ms per chunk.
- Pi0.5 timing while Studio records.

## Not found

- Any Gemma 4 E4B tokens-per-second figure on the Arc B390.
- Whisper or Parakeet timing on NPU 5.
- Latency or accuracy for INT4/INT8 Pi0.5.
- Confirmation that `physicalai export` accepts a LeRobot 0.7 `pi05` checkpoint.
- A working Gemma 4 E4B + image + tools example in OpenVINO GenAI.

## Left on the Intel laptop

`~/so101-ovbench/`: `ov_probe.py`, `ov_parity.py`, `patchcore/model.{xml,bin}` (copy of the 116 MB export), `cache/` (NPU blobs). No process running, no environment changed.

## Sources

- Intel, Optimizing π0.5 on Core Ultra Series 3: https://docs.openedgeplatform.intel.com/2026.2/OEP-articles/publications/optimizing-pi0.5-lva-model.html
- Nota AI π0.5 OpenVINO IRs (latency table, export pitfalls): https://huggingface.co/geonmin-kim/nota-pi05-libero-vtp-drift-openvino
- OpenVINO π0.5 IRs: https://huggingface.co/OpenVINO/pi05-libero-fp16-ov , https://huggingface.co/OpenVINO/pi05-snapflow-libero-int4-ov
- π0.5 DROID FP16 export: https://huggingface.co/pawanpaudel93/pi05-droid-fp16-ov
- ExecuTorch issue, LeRobot policies on OpenVINO: https://github.com/pytorch/executorch/issues/24325
- OpenVINO issue 40374, GPU f16 wrong for SmolVLA prefix: https://github.com/openvinotoolkit/openvino/issues/40374
- SmolVLA on Arc B390: https://github.com/Catnip-harvest/so101-dinner-table-openvino
- SmolVLA on NPU: https://github.com/chalkp/so101-smolvla-edge
- OpenVINO release notes 2026.x: https://docs.openvino.ai/2026/about-openvino/release-notes-openvino.html
- OpenVINO GenAI on NPU: https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.html
- Gemma 4 E4B OpenVINO builds: https://huggingface.co/OpenVINO/gemma-4-E4B-it-int4-ov , https://huggingface.co/OpenVINO/gemma-4-E4B-it-int8-ov , https://huggingface.co/open-edge-platform/gemma-4-e4b-it-int4-ov-dls
- Gemma 4 on NPU, community: https://github.com/semini080220-ship-it/gemma4-npu , https://huggingface.co/ryugyosoft/gemma-4-E4B-it-npu
- OpenVINO GenAI tool-template bug: https://github.com/openvinotoolkit/openvino.genai/issues/5148
- Gemma 4 function calling: https://ai.google.dev/gemma/docs/capabilities/text/function-calling-gemma4
- llama.cpp backends on Panther Lake: https://grigio.org/benchmarking-llama-cpp-backends-on-intel-panther-lake-vulkan-vs-sycl-vs-openvino-vs-cpu/
- inferzero: https://github.com/bschooled/inferzero ; NoLlama benchmarks: https://github.com/aweussom/NoLlama/blob/main/docs/BENCHMARKS.md
- Parakeet: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3 , https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx , https://github.com/cibernox/wyoming-parakeet-on-intel-npu , https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html
- Nemotron streaming ASR: https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b
- HF API listing used for the Parakeet check: https://huggingface.co/api/models?author=nvidia&search=parakeet
- Whisper on NPU: https://github.com/ryan4yin/nix-config/pull/472 , https://github.com/elizaOS/eliza/issues/7633 , https://huggingface.co/jermalk/whisper-large-v3-turbo-int8-ov
- Ultralytics OpenVINO benchmarks: https://github.com/ultralytics/inference/pull/565 , https://github.com/ultralytics/ultralytics/pull/27128 , https://github.com/ultralytics/ultralytics/blob/main/docs/en/integrations/openvino.md
- YOLOE: https://docs.ultralytics.com/models/yoloe , https://github.com/ultralytics/ultralytics/pull/26920 , https://github.com/ultralytics/ultralytics/pull/26856
- Kokoro: https://huggingface.co/OpenVINO/Kokoro-82M-int8-ov , https://docs.openvino.ai/2026/model-server/ovms_demos_audio.html , https://github.com/sortedcord/kokorolake , https://github.com/karanshukla/vinoPop/issues/45
- Piper speed: https://doi.org/10.3390/app16168157
- OpenVINO GPU device and latency guidance: https://docs.openvino.ai/2025/openvino-workflow/running-inference/inference-devices-and-modes/gpu-device.html , https://docs.openvino.ai/2024/openvino-workflow/running-inference/optimize-inference/optimizing-latency.html
- Intel Core Ultra X9 388H specification: https://www.intel.com/content/www/us/en/products/sku/245526/intel-core-ultra-x9-processor-388h-18m-cache-up-to-5-10-ghz/specifications.html
