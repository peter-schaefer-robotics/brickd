# Gemma 4 E4B planner on OpenVINO vs llama.cpp (2026-12-06, 10:44–11:50 CET): works, ~10 % faster, demo stays on llama.cpp

Tags: **measured** (robot laptop, Core Ultra X9 388H, Arc B390 iGPU, on mains), **cited**.

## Decision
**For the demo, the planner stays on llama.cpp Vulkan.** Gemma runs fine on OpenVINO, and slightly faster, but the switch would come a few hours before judging and the gain is small:
- llama.cpp is the backend the whole chain was built and tested on (speech → plan → inspection → replan → arm). The OpenVINO backend has only seen 6 planner runs on a made-up scene, never the live chain.
- Intel labels the INT4 build "experimental, not fully validated" [cited: HF card `OpenVINO/gemma-4-E4B-it-int4-ov`]. Its stability under our prompts (ambiguous instructions, inspection follow-ups, long sessions) is not tested.
- OpenVINO Model Server turns the conversation differently: empty turns after tool results, `<eos>` left in the text. Our planner absorbed both, but they are untested paths in a live demo.
- The gain is 1–2 s on a 8–10 s plan, and Gemma plans only while the arm is idle. Plan time is not what limits a sort cycle.

On 5 December it was skipped as "no proven gain" (`docs/experiments/2026-12-05-openvino-speedups.md` §3). This finding replaces that guess with measurements.

## What was measured (11:37–11:45, arm idle, chain stopped, no other job on the iGPU)
| | llama.cpp Vulkan (deployed) | OpenVINO Model Server 2026.5 |
|---|---|---|
| Model | Gemma 4 E4B Q4_0 GGUF + Q8 mmproj, llama.cpp b13004 | `OpenVINO/gemma-4-E4B-it-int4-ov` (INT4_ASYM, group 128), Docker `openvino/model_server:2026.5.0-gpu`, `--target_device GPU --tool_parser gemma4 --reasoning_parser gemma4` |
| Load time | already running | 17 s (incl. GPU compile, cache dir) |
| Real planner: valid plans (3 instructions × 2, tools + 307 KB overhead image) | 6/6 | 6/6, same commands as llama.cpp |
| Median s per plan | 9.9 | **8.2** |
| Calls per plan | 2.5 (every call a tool call) | 4.2 (11 of 25 calls without a tool call: empty turns and text, see below) |
| Decode, 3 × 200 forced tokens, two runs | 20.0 / 21.6 tok/s | **23.9 / 23.0 tok/s** (+10 %) |
| Prefill, 2,639-token prompt, no prefix cache | 1,668 tok/s | **1,901 tok/s** (+14 %) |
| Package energy per token, two runs with the order swapped | 1.63 / 1.26 J | 1.29 / 1.42 J (no clear winner; background ~17 W) |

Per-call breakdown on llama.cpp (server timings): ~765 new prompt tokens on the first call in 0.9 s, then ~100–150 per later call thanks to the prompt cache; 50–90 generated tokens per call at ~21 tok/s. Generation dominates a plan on both backends.

Published numbers agree: OpenVINO INT4 E4B ≈ 24 tok/s on a Panther Lake iGPU, 18.5 tok/s on Lunar Lake [cited]. Gemma 4 MTP speculative decoding in OpenVINO GenAI is experimental and currently slower than plain decoding [cited: openvino.genai#4594].

## Quirks seen with OpenVINO Model Server
1. After a tool result the model often answers with an empty message (1 token). Our planner then sends its "respond with one of these tool calls" nudge, and the next call is correct. Costs ~0.4 s per tool round. This could come from OVMS's Gemma 4 chat template or from the quantisation; not isolated.
2. `<eos>` stays in `content` next to parsed `tool_calls`. Harmless for our client.
3. In 3 of 6 plans the first call was plain text instead of a tool call: twice the question "What is the color of the good bin G1?" (the scene table names G1 as `bin_good`), once an explanation of the plan. The nudge fixed each. llama.cpp answered every one of its 15 calls with a tool call.
4. Repeats are not always identical: the same instruction gave identical token counts per call in 2 of 3 cases, different ones in the third (temperature 0.2 in our client, so some variation is expected on both backends).

## Not done (would decide a switch after the hackathon)
- Quant stability: INT8 build as reference (`OpenVINO/gemma-4-E4B-it-int8-ov`, 8.4 GB), a ~12-instruction suite (ambiguous → ask_operator, colour sorting, inspection follow-ups) × 3 on INT4 OV / INT8 OV / llama.cpp, and a 50+ request soak for memory and crashes (known: Gemma 4 VLM memory grows with prompt length per request [cited: openvino.genai#5095]).
- One session of the real chain on OpenVINO (`--gemma-url http://<laptop>:18792/v3`).
- If both pass, switching is one flag; llama.cpp can stay as the fallback on :18790.

## Problems along the way
- Hugging Face Xet downloads stalled twice on the venue wifi; plain `curl -C -` on the resolve URLs worked (sha256 verified against HF).
- A first benchmark from the owner's laptop was invalid: Tailscale went through a DERP relay (0.25 MB/s) and each call re-sends the image. Benchmarks must run on the robot laptop.
- A run at 11:17 was invalid because another session's `accel_bench.py --torch-xpu --throughput` had the iGPU (llama.cpp decode fell to 6 tok/s). The bench now waits for the chain to be idle and for no other accelerator job.
- OVMS from a systemd user unit: `permission denied` on the Docker socket (we manager lacks the docker group). Start it from an SSH shell.

## Reproduce
On the robot laptop (`~/so101-bench/`, copies of the repo scripts):
```bash
bash gemma_ov_intel.sh start                          # OVMS on :18792 (from ssh); stop: bash gemma_ov_intel.sh stop
PYTHONPATH=~/intelhack-main/so101-lab ~/so101-vla-env/bin/python gemma_backend_bench.py --image overlay.png \
    --guard-url http://127.0.0.1:18800/api/state --repeats 2 --out gemma_cmp \
    --endpoint llamacpp=http://<laptop>:18790/v1 --endpoint openvino=http://<laptop>:18792/v3
~/so101-vla-env/bin/python gemma_micro.py  llamacpp=http://<laptop>:18790/v1 openvino=http://<laptop>:18792/v3
~/so101-vla-env/bin/python gemma_energy.py llamacpp=http://<laptop>:18790/v1 openvino=http://<laptop>:18792/v3
```
Scripts: `so101-lab/scripts/gemma_backend_bench.py` (real `Orchestrator.plan`, times every call), `gemma_micro.py` (prefill/decode), `gemma_energy.py` (RAPL J/token), `gemma_ov_intel.sh`, `gemma_ov_compare_intel.sh`. Results: `so101-lab/docs/bench/gemma_2026-12-06/`. Model on the laptop: `~/so101-gemma/ov/gemma-4-E4B-it-int4-ov/`; venv with openvino-genai 2026.5: `~/so101-ovgenai-env`.

## State at 11:50
Both Gemma servers were stopped on the owner's request. Restart llama.cpp before the demo: `bash so101-lab/scripts/gemma_server_intel.sh start`.

## Sources
- https://huggingface.co/OpenVINO/gemma-4-E4B-it-int4-ov
- https://docs.openvino.ai/2026/model-server/ovms_docs_parameters.html (tool_parser `gemma4`)
- https://github.com/jlee52tw/gemma4-openvino-genai (Panther Lake iGPU numbers)
- https://zenn.dev/jkudo/articles/ae85d7d099e672?locale=en (Lunar Lake numbers)
- https://github.com/openvinotoolkit/openvino.genai/issues/4594 (MTP)
- https://github.com/openvinotoolkit/openvino.genai/issues/5095 (Gemma 4 VLM memory)
