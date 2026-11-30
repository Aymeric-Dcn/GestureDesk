"""Jarvis: transcript -> wake word -> intent -> action -> spoken answer."""
from __future__ import annotations

import subprocess
import time

from .intents import DEFAULT_DEVICE_WORDS, Intent, parse
from .text import find_wake

DEVICE_NAMES = {"none": "les enceintes", "headset": "le casque", "airpods": "les AirPods"}


class Assistant:
    """Everything it acts on is injected, so it can be tested without Windows:
    backend: audio_win-like module (set_volume, get_volume, set_mute, media_play, media_pause)
    runner:  ActionRunner (press_combo) — switcher: AudioSwitcher — hooks: {"gestures": fn, "lock": fn}
    """

    def __init__(self, cfg: dict, speaker, backend=None, runner=None, switcher=None, hooks=None,
                 log=print, beep=None, clock=time.monotonic):
        self.wake = cfg.get("wake", "jarvis")
        self.apps = cfg.get("apps") or {}
        self.device_words = cfg.get("devices") or DEFAULT_DEVICE_WORDS
        self.follow_s = float(cfg.get("follow_up", 6))
        self.speaker, self.backend, self.runner, self.switcher = speaker, backend, runner, switcher
        self.hooks = hooks or {}
        self.log, self.beep, self.clock = log, beep or (lambda kind="wake": None), clock
        self.follow_until = 0.0

    # ---- text in ----
    def handle_text(self, text: str):
        """Returns the executed Intent, or None if the sentence wasn't for Jarvis."""
        cmd = find_wake(text, self.wake)
        if cmd is None:
            if self.clock() > self.follow_until:
                return None
            cmd = text                         # follow-up after "Jarvis ?"
        self.follow_until = 0.0
        intent = parse(cmd, self.device_words, self.apps)
        self.log(f"[voice] \"{text}\" -> {intent.name} {intent.args or ''}")
        self.execute(intent)
        return intent

    # ---- actions ----
    def _keys(self, combo):
        if self.runner:
            self.runner.press_combo(combo)

    def execute(self, it: Intent):
        a, say = it.args, self.speaker.say
        n = it.name
        if n == "wake_only":
            self.beep("wake")
            say("Oui ?")
            self.follow_until = self.clock() + self.follow_s
        elif n == "media_pause":
            if not (self.backend and self.backend.media_pause()):
                self._keys("media_play_pause")
        elif n == "media_play":
            if not (self.backend and self.backend.media_play()):
                self._keys("media_play_pause")
        elif n == "media_next":
            self._keys("media_next")
        elif n == "media_previous":
            self._keys("media_previous")
        elif n == "volume_set":
            self.backend.set_volume(a["value"])
            say(f"Volume {a['value']}")
        elif n == "volume_change":
            v = max(0, min(100, self.backend.get_volume() + a["delta"]))
            self.backend.set_volume(v)
            say(f"Volume {v}")
        elif n == "mute":
            self.backend.set_mute(a["on"])
            if not a["on"]:
                say("Son rétabli")
        elif n == "audio_device":
            if self.switcher:
                self.switcher.switch(a["label"])
            say(f"Son sur {DEVICE_NAMES.get(a['label'], a['label'])}")
        elif n == "open_app":
            subprocess.Popen(self.apps[a["app"]], shell=True)
            say(f"J'ouvre {a['app']}")
        elif n == "unknown_app":
            say(f"Je ne connais pas {a['app']}. Ajoute-le dans la config.")
        elif n == "lock":
            say("Je verrouille")
            if "lock" in self.hooks:
                self.hooks["lock"]()
        elif n == "time":
            t = time.localtime()
            say(f"Il est {t.tm_hour} heures {t.tm_min:02d}" if t.tm_min else f"Il est {t.tm_hour} heures")
        elif n == "screenshot":
            self._keys("win+shift+s")
        elif n == "gestures":
            if "gestures" in self.hooks:
                self.hooks["gestures"](a["on"])
            say("Gestes activés" if a["on"] else "Gestes désactivés")
        else:
            self.beep("error")
            say("Je n'ai pas compris")


def run_loop(assistant: Assistant, listener, transcriber, log=print, stop=None):
    """Main voice loop: utterance -> transcript -> assistant."""
    import queue
    while not (stop and stop.is_set()):
        try:
            pcm = listener.utterances.get(timeout=0.5)
        except queue.Empty:
            continue
        t0 = time.perf_counter()
        text = transcriber(pcm)
        if text:
            log(f"[voice] heard ({(time.perf_counter() - t0) * 1000:.0f} ms): {text}")
            try:
                assistant.handle_text(text)
            except Exception as e:                 # never let a command kill the loop
                log(f"[voice] error: {e}")
