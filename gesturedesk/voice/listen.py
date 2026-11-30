"""Microphone -> utterances: cuts the audio stream into sentences with a voice
activity detector (webrtcvad), then hands each sentence to the transcriber.

The microphone is Windows' default input, so it follows the automatic audio
switching (headset mic when wearing the headset).
"""
from __future__ import annotations

import queue
import threading
from collections import deque

RATE = 16000
FRAME_MS = 30
FRAME_BYTES = RATE * FRAME_MS // 1000 * 2      # 16-bit mono


class Segmenter:
    """Pure logic, fed with (frame, is_speech): returns a whole utterance (bytes) when it ends.

    start: `start_voiced` voiced frames among the last `start_window`
    end:   `end_silence_ms` of silence, or `max_ms` reached
    keeps `preroll_ms` of audio before the start, so the first syllable isn't cut.
    """

    def __init__(self, start_voiced=3, start_window=5, end_silence_ms=700, preroll_ms=300,
                 max_ms=12000, min_ms=400):
        self.start_voiced, self.start_window = start_voiced, start_window
        self.end_frames = end_silence_ms // FRAME_MS
        self.max_frames, self.min_frames = max_ms // FRAME_MS, min_ms // FRAME_MS
        self.pre = deque(maxlen=max(preroll_ms // FRAME_MS, start_window))
        self.recent = deque(maxlen=start_window)
        self.buf: list[bytes] | None = None
        self.silence = 0

    def feed(self, frame: bytes, speech: bool):
        if self.buf is None:
            self.pre.append(frame)
            self.recent.append(speech)
            if sum(self.recent) >= self.start_voiced:
                self.buf, self.silence = list(self.pre), 0
                self.pre.clear()
                self.recent.clear()
            return None
        self.buf.append(frame)
        self.silence = 0 if speech else self.silence + 1
        if self.silence >= self.end_frames or len(self.buf) >= self.max_frames:
            out, self.buf = self.buf, None
            voiced = len(out) - self.silence
            return b"".join(out) if voiced >= self.min_frames else None
        return None


class Listener:
    """Background capture: `utterances` is a queue of 16 kHz mono int16 bytes."""

    def __init__(self, aggressiveness=2, device=None, **segmenter_kw):
        import webrtcvad
        self.vad = webrtcvad.Vad(aggressiveness)
        self.seg = Segmenter(**segmenter_kw)
        self.device = device
        self.frames: queue.Queue = queue.Queue()
        self.utterances: queue.Queue = queue.Queue()
        self.muted = threading.Event()        # set while the assistant speaks (no self-listening)
        self._stop = threading.Event()

    def _callback(self, indata, frames, time_info, status):
        if not self.muted.is_set():
            self.frames.put(bytes(indata))

    def _worker(self):
        pending = b""
        while not self._stop.is_set():
            try:
                pending += self.frames.get(timeout=0.2)
            except queue.Empty:
                continue
            while len(pending) >= FRAME_BYTES:
                frame, pending = pending[:FRAME_BYTES], pending[FRAME_BYTES:]
                out = self.seg.feed(frame, self.vad.is_speech(frame, RATE))
                if out:
                    self.utterances.put(out)

    def start(self):
        import sounddevice as sd
        self.stream = sd.RawInputStream(samplerate=RATE, channels=1, dtype="int16",
                                        blocksize=FRAME_BYTES // 2, device=self.device,
                                        callback=self._callback)
        self.stream.start()
        threading.Thread(target=self._worker, daemon=True, name="vad").start()

    def stop(self):
        self._stop.set()
        self.stream.stop()
        self.stream.close()
