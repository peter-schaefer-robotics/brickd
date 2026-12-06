"""Text-to-speech for the chain: Kokoro 82M v1.0 (kokoro-onnx, int8) on the CPU (owner 2026-12-06: "install
parakeet on the intel laptop and maybe some tts").

Measured on the Intel laptop (Core Ultra X9 388H): load 0.3 s, a 3.1 s sentence in 0.43 s (~7x real time); Parakeet
(src/chain/speech.py) transcribes it back word for word.

Not a project dependency; installed beside the project like the speech-to-text package:

    <venv>/bin/pip install --target ~/.cache/so101-speech/pylib "onnx-asr[cpu,hub]" kokoro-onnx soundfile

The model files (kokoro-v1.0.int8.onnx 88 MB, voices-v1.0.bin 27 MB) are downloaded to ~/.cache/so101-speech/kokoro
on the first load. `Speaker.say(text)` speaks in the background on this machine's speaker (pw-play, else aplay);
only the newest waiting sentence is kept, so the robot never talks minutes behind.
"""
from __future__ import annotations

import io
import logging
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger("chain.tts")
ROOT = Path.home() / ".cache/so101-speech"
PYLIB = ROOT / "pylib"
MODEL_DIR = ROOT / "kokoro"
FILES = ("kokoro-v1.0.int8.onnx", "voices-v1.0.bin")
URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"


def installed() -> bool:
    return (PYLIB / "kokoro_onnx").is_dir()


def to_wav(audio: np.ndarray, sr: int) -> bytes:
    pcm = (np.clip(np.asarray(audio, np.float32), -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class Speaker:
    label = "Kokoro 82M v1.0 (kokoro-onnx int8, CPU)"

    def __init__(self, voice: str = "af_heart", speed: float = 1.05, lang: str = "en-us"):
        self.voice, self.speed, self.lang = voice, speed, lang
        self.model = None
        self._lock = threading.Lock()
        self._pending: str | None = None
        self._wake = threading.Event()
        self._worker = None
        self.player = next((p for p in ("pw-play", "aplay") if shutil.which(p)), None)

    def load(self):
        with self._lock:
            if self.model is not None:
                return self
            if str(PYLIB) not in sys.path:
                sys.path.append(str(PYLIB))      # at the end: the project's own numpy stays first
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            for f in FILES:
                if not (MODEL_DIR / f).exists():
                    urllib.request.urlretrieve(URL + f, MODEL_DIR / f)
            from kokoro_onnx import Kokoro
            self.model = Kokoro(str(MODEL_DIR / FILES[0]), str(MODEL_DIR / FILES[1]))
        return self

    def synth(self, text: str) -> tuple[np.ndarray, int]:
        self.load()
        audio, sr = self.model.create(text, voice=self.voice, speed=self.speed, lang=self.lang)
        return audio, sr

    def wav(self, text: str) -> bytes:
        return to_wav(*self.synth(text))

    def say(self, text: str):
        """Speak in the background; a newer sentence replaces one still waiting."""
        text = " ".join(str(text or "").split())
        if not text or self.player is None:
            return
        self._pending = text
        self._wake.set()
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._run, daemon=True, name="tts")
            self._worker.start()

    def _run(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            text, self._pending = self._pending, None
            if not text:
                continue
            try:
                t0 = time.perf_counter()
                data = self.wav(text)
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    f.write(data)
                log.info("tts %.2f s: %s", time.perf_counter() - t0, text[:80])
                subprocess.run([self.player, f.name], timeout=60, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                Path(f.name).unlink(missing_ok=True)
            except Exception:
                log.exception("tts")
