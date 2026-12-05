"""Chat client for the Gemma planner, tuned for latency on the Intel laptop (llama.cpp Vulkan, Arc B390).

Measured 2026-12-05 (laptop on battery, `scripts/gemma_bench.py`, three instructions on one scene): the server
generates 30 tokens/s whatever the flags, so a plan costs what it generates. Three request-side changes took a plan
from 7-25 s to 7-10 s over the relayed Tailscale link (5-6.5 s without the image):
  * ``tool_choice: required``  the model cannot answer in plain text, which used to cost a whole extra turn
  * a keep-it-short rule       'reasoning' strings fell from 180-560 tokens to 50-95
  * ``max_tokens`` 400         a runaway answer is cut after ~13 s instead of ~50 s
The overlay image is re-encoded as JPEG (a 640x480 PNG is ~330 kB as base64, slow over a relayed link); the same
bytes are sent on every turn so the server's prompt cache keeps matching. ``warm()`` evaluates the system prompt and
the tool list once (about 2,000 tokens, 6 s cold), so the first real plan is as fast as the later ones.

The orchestrator only needs ``client(messages, tools) -> assistant message``; ``last`` holds the server's timings.
"""
from __future__ import annotations

import base64
import hashlib
import json
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

DEFAULT_URL = "http://<robot-laptop-ip>:18790/v1"     # so101-gemma unit on the Intel laptop (Tailscale address)
TERSE = " Be brief: every 'reasoning', 'explanation' and 'question' string is one short sentence of at most 15 words."


class FastChat:
    def __init__(self, base_url: str | None = None, model: str = "gemma-4-E4B-it", *, tool_choice: str = "required",
                 terse: bool = True, max_tokens: int = 400, temperature: float = 0.2, jpeg_quality: int = 88,
                 image_px: int = 0, timeout: float = 120.0):
        self.base_url = (base_url or DEFAULT_URL).rstrip("/")
        self.model, self.tool_choice, self.terse = model, tool_choice, terse
        self.max_tokens, self.temperature, self.timeout = max_tokens, temperature, timeout
        self.jpeg_quality, self.image_px = jpeg_quality, image_px
        self._images: dict[str, str] = {}
        self.last: dict = {}

    # ---- request shaping --------------------------------------------------------------------------------------
    def _image(self, url: str) -> str:
        if not url.startswith("data:image/png;base64,"):
            return url
        key = hashlib.sha1(url.encode()).hexdigest()
        if key not in self._images:
            bgr = cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
            if self.image_px and bgr.shape[1] > self.image_px:
                bgr = cv2.resize(bgr, (self.image_px, round(bgr.shape[0] * self.image_px / bgr.shape[1])), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            self._images[key] = "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ok else url
        return self._images[key]

    def shape(self, messages: list) -> list:
        """A copy of the conversation as it is sent: terse rule on the system prompt, images as JPEG."""
        out = []
        for m in messages:
            content = m.get("content")
            if m.get("role") == "system" and self.terse and isinstance(content, str) and not content.endswith(TERSE):
                m = {**m, "content": content + TERSE}
            elif isinstance(content, list):
                m = {**m, "content": [{**p, "image_url": {**p["image_url"], "url": self._image(p["image_url"]["url"])}}
                                      if p.get("type") == "image_url" else p for p in content]}
            out.append(m)
        return out

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(self.base_url + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Gemma endpoint {self.base_url} returned {exc.code}: {exc.read()[:400]!r}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"Gemma endpoint {self.base_url} unreachable: {getattr(exc, 'reason', exc)}") from exc

    # ---- calls ------------------------------------------------------------------------------------------------
    def __call__(self, messages, tools):
        body = {"model": self.model, "messages": self.shape(messages), "tools": tools,
                "tool_choice": self.tool_choice if tools else "auto", "temperature": self.temperature,
                "max_tokens": self.max_tokens, "chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.perf_counter()
        data = self._post(body)
        tm = data.get("timings") or {}
        self.last = {"wall_ms": round((time.perf_counter() - t0) * 1000), "prompt_new": tm.get("prompt_n"),
                     "prompt_cached": tm.get("cache_n"), "prompt_ms": round(tm.get("prompt_ms") or 0),
                     "gen_tokens": tm.get("predicted_n"), "gen_ms": round(tm.get("predicted_ms") or 0),
                     "tok_s": round(tm.get("predicted_per_second") or 0, 1),
                     "finish": data["choices"][0].get("finish_reason")}
        return data["choices"][0]["message"]

    def health(self) -> bool:
        try:
            with urllib.request.urlopen(self.base_url.rsplit("/v1", 1)[0] + "/health", timeout=3) as resp:
                return resp.status == 200
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    def warm(self) -> dict:
        """Evaluate the planner's fixed prefix (system prompt + planning tools) once so it sits in the prompt cache."""
        from src.orchestrator.gemma import EXECUTION_TOOLS, PLANNING, SYSTEM_PROMPT, TOOLS

        tools = [t for t in TOOLS + EXECUTION_TOOLS if t["function"]["name"] in PLANNING]
        body = {"model": self.model, "tools": tools, "tool_choice": "auto", "temperature": 0.0, "max_tokens": 1,
                "messages": self.shape([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "ready?"}]),
                "chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.perf_counter()
        tm = self._post(body).get("timings") or {}
        return {"wall_ms": round((time.perf_counter() - t0) * 1000), "prompt_new": tm.get("prompt_n"),
                "prompt_cached": tm.get("cache_n")}
