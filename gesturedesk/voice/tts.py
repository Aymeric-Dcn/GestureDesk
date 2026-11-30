"""Spoken answers with the voices built into Windows (SAPI), French if installed.

Runs in its own thread (pyttsx3 must stay on one thread). While speaking, the
listener is muted so the assistant doesn't hear itself.
"""
from __future__ import annotations

import queue
import sys
import threading
import time


def beep(kind="wake"):
    if sys.platform == "win32":
        import winsound
        if kind == "wake":
            winsound.Beep(880, 60)
        else:
            winsound.Beep(440, 120)


class Speaker:
    def __init__(self, listener=None, rate=185, log=print, enabled=True):
        self.listener, self.rate, self.log, self.enabled = listener, rate, log, enabled
        self.q: queue.Queue = queue.Queue()
        if enabled:
            threading.Thread(target=self._worker, daemon=True, name="tts").start()

    def say(self, text):
        self.log(f"[jarvis] {text}")
        if self.enabled:
            self.q.put(text)

    def _worker(self):
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        for v in engine.getProperty("voices"):
            ident = f"{v.id} {v.name} {getattr(v, 'languages', '')}".lower()
            if "fr" in ident or "french" in ident or "hortense" in ident or "julie" in ident:
                engine.setProperty("voice", v.id)
                break
        else:
            self.log("[voice] no French Windows voice found (Settings > Time & language > Speech)")
        while True:
            text = self.q.get()
            if self.listener:
                self.listener.muted.set()
            try:
                engine.say(text)
                engine.runAndWait()
            finally:
                time.sleep(0.3)               # tail of the sound
                if self.listener:
                    self.listener.muted.clear()
