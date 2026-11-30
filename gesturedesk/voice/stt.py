"""Speech to text with faster-whisper, on the GPU when possible.

large-v3-turbo in float16 on an RTX 4070 Super: a short command takes a few
tenths of a second, and French is far better than with the small models.
"""
from __future__ import annotations

import os
import sys

import numpy as np


def add_cuda_dlls():
    """pip's nvidia-cublas-cu12 / nvidia-cudnn-cu12 put their DLLs in site-packages/nvidia/*/bin,
    which Windows doesn't search by itself."""
    if sys.platform != "win32":
        return
    try:
        import nvidia
    except ImportError:
        return
    for base in list(nvidia.__path__):
        for sub in os.listdir(base):
            b = os.path.join(base, sub, "bin")
            if os.path.isdir(b):
                os.add_dll_directory(b)
                os.environ["PATH"] = b + os.pathsep + os.environ.get("PATH", "")


class Transcriber:
    def __init__(self, model="large-v3-turbo", device="auto", language="fr", prompt="Jarvis.", log=print):
        add_cuda_dlls()
        from faster_whisper import WhisperModel
        self.language, self.prompt, self.log = language, prompt, log
        self.model = None
        if device in ("auto", "cuda"):
            try:
                self.model = WhisperModel(model, device="cuda", compute_type="float16")
                self._transcribe(np.zeros(16000, np.float32))           # warm-up: fails now if CUDA libs are missing
                self.device = "cuda"
            except Exception as e:
                if device == "cuda":
                    raise
                log(f"[voice] GPU unavailable ({e}); using the CPU (slower)")
                self.model = None
        if self.model is None:
            self.model = WhisperModel(model if device == "cpu" else "small", device="cpu", compute_type="int8")
            self.device = "cpu"
        log(f"[voice] Whisper {model if self.device == 'cuda' else 'small'} on {self.device}")

    def _transcribe(self, audio):
        segments, _ = self.model.transcribe(
            audio, language=self.language, beam_size=1, initial_prompt=self.prompt,
            condition_on_previous_text=False, without_timestamps=True, vad_filter=False)
        return " ".join(s.text.strip() for s in segments).strip()

    def __call__(self, pcm: bytes) -> str:
        audio = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
        return self._transcribe(audio)
