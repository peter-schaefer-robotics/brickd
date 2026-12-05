"""Speech-to-text for the chain: NVIDIA Parakeet TDT 0.6B v3 (multilingual, 25 European languages) on the CPU.

The model the owner named ("Parakeet 3.1 0.8B") does not exist on Hugging Face (checked 2026-12-05,
docs/experiments/2026-12-05-openvino-speedups.md); ``nvidia/parakeet-tdt-0.6b-v3`` is the closest. It runs through the
``onnx-asr`` package (ONNX export ``istupakov/parakeet-tdt-0.6b-v3-onnx``, int8). There is no OpenVINO IR of it.

The package is not a project dependency. Install it beside the project, nothing in the project venv changes:

    uv pip install --target ~/.cache/so101-speech/pylib --python <venv python> "onnx-asr[cpu,hub]"

The model (int8) is downloaded from Hugging Face on the first ``load()``.
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

PYLIB = Path.home() / ".cache/so101-speech/pylib"
MODEL = "nemo-parakeet-tdt-0.6b-v3"


def installed() -> bool:
    return (PYLIB / "onnx_asr").is_dir() or importlib.util.find_spec("onnx_asr") is not None


class Parakeet:
    label = f"Parakeet TDT 0.6B v3 (onnx-asr, int8, CPU)"

    def __init__(self, quantization: str | None = "int8", threads: int = 4):
        self.quantization, self.threads = quantization, threads
        self.model = None
        self.load_s = None

    def load(self):
        if self.model is not None:
            return self
        if PYLIB.is_dir() and str(PYLIB) not in sys.path:
            sys.path.append(str(PYLIB))        # at the end: the project's own numpy stays first
        import onnx_asr
        import onnxruntime as rt

        opts = rt.SessionOptions()
        opts.intra_op_num_threads = self.threads
        t0 = time.perf_counter()
        self.model = onnx_asr.load_model(MODEL, quantization=self.quantization, sess_options=opts,
                                         providers=["CPUExecutionProvider"])
        self.load_s = round(time.perf_counter() - t0, 2)
        return self

    def transcribe(self, wav_path) -> tuple[str, float]:
        """16 kHz mono WAV file -> (text, seconds it took)."""
        self.load()
        t0 = time.perf_counter()
        text = self.model.recognize(str(wav_path))
        return str(text).strip(), round(time.perf_counter() - t0, 3)
