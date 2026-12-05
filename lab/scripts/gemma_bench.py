"""Time the Gemma planner end to end (plan only, no robot) against a running OpenAI-compatible server.

    GEMMA_BASE_URL=http://<robot-laptop-ip>:18790/v1 python scripts/gemma_bench.py [--label tuned] [--repeat 2] [--image-px 512]

For every model turn it prints the wall time and the server's own timings (prompt tokens evaluated, cached tokens,
generated tokens, ms for each), so one can see whether the image, the prompt or the generation costs the time.
Scene: the orchestrator example (seed 7, 5 mixed bricks). Results are appended to runs/gemma_bench/<label>.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

import cv2

INSTRUCTIONS = [      # scene seed 7: one clear two-step plan, one ambiguous request, one inspection
    "put the yellow brick into the bowl, then the blue 2x4 brick to the bottom-left quadrant",
    "pick up the green brick",
    "inspect the blue 2x2 brick and sort it",
]
TERSE = " Be brief: every 'reasoning', 'explanation' and 'question' string is one short sentence of at most 15 words."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="run")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--image-px", type=int, default=0, help="resize the overlay to this width before sending (0 = as rendered)")
    ap.add_argument("--no-image", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--tool-choice", default="auto", choices=["auto", "required"])
    ap.add_argument("--terse", action="store_true", help="append a keep-it-short rule to the system prompt")
    ap.add_argument("--show-scene", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("runs/gemma_bench"))
    args = ap.parse_args()

    from src.orchestrator.gemma import ChatClient, Orchestrator
    from src.orchestrator.overlay import OverheadView
    from src.sim.env import SO101Env

    turns = []

    class TimedChat(ChatClient):
        def __call__(self, messages, tools):
            if args.terse and messages and messages[0]["role"] == "system" and not messages[0]["content"].endswith(TERSE):
                messages[0] = {**messages[0], "content": messages[0]["content"] + TERSE}
            body = {"model": self.model, "messages": messages, "tools": tools, "tool_choice": args.tool_choice,
                    "temperature": self.temperature, "max_tokens": args.max_tokens or self.max_tokens,
                    "chat_template_kwargs": {"enable_thinking": bool(self.think)}}
            req = urllib.request.Request(self.base_url + "/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
            wall = round((time.perf_counter() - t0) * 1000)
            tm, usage = data.get("timings") or {}, data.get("usage") or {}
            msg = data["choices"][0]["message"]
            turns.append({"wall_ms": wall, "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"),
                          "prompt_ms": round(tm.get("prompt_ms") or 0), "predicted_n": tm.get("predicted_n"),
                          "predicted_ms": round(tm.get("predicted_ms") or 0), "tok_s": round(tm.get("predicted_per_second") or 0, 1),
                          "prompt_tokens": usage.get("prompt_tokens"),
                          "calls": [c["function"]["name"] for c in (msg.get("tool_calls") or [])]})
            return msg

    env = SO101Env(dr_profile="nominal", held_out=False, wrist_color_mode="rgb")
    env.reset(seed=7, options={"task": 4, "brick_count": 5})
    ids, raw, overlay = OverheadView().snapshot(env)
    if args.image_px and overlay.shape[1] != args.image_px:
        overlay = cv2.resize(overlay, (args.image_px, round(overlay.shape[0] * args.image_px / overlay.shape[1])),
                             interpolation=cv2.INTER_AREA)
    if args.show_scene:
        print(ids.describe())
        return
    print(f"server {os.environ.get('GEMMA_BASE_URL')}  overlay {overlay.shape[1]}x{overlay.shape[0]}  label {args.label}")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for rep in range(args.repeat):
        for text in INSTRUCTIONS:
            turns.clear()
            orch = Orchestrator(TimedChat(), send_image=not args.no_image)
            t0 = time.perf_counter()
            plan = orch.plan(text, ids, overlay)
            total = round(time.perf_counter() - t0, 2)
            row = {"label": args.label, "rep": rep, "instruction": text, "status": plan.status, "seconds": total,
                   "commands": plan.commands, "question": plan.question, "turns": list(turns)}
            rows.append(row)
            print(f"\n[{rep}] {total:6.2f} s  {plan.status:8s} {text!r}\n      -> {plan.commands or plan.question}")
            for t in turns:
                print(f"      turn {t['wall_ms']:6d} ms | prompt {t['prompt_n']} new / {t['cache_n']} cached in {t['prompt_ms']} ms"
                      f" | gen {t['predicted_n']} tok in {t['predicted_ms']} ms ({t['tok_s']} tok/s) | {t['calls']}")
    with (args.out / f"{args.label}.jsonl").open("a") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    warm = [r["seconds"] for r in rows if r["rep"] > 0] or [r["seconds"] for r in rows]
    print(f"\n{args.label}: first pass {[r['seconds'] for r in rows if r['rep'] == 0]} s, later passes mean "
          f"{sum(warm) / len(warm):.2f} s")


if __name__ == "__main__":
    main()
