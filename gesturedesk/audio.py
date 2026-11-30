"""Audio profile switching, independent of the platform backend.

When the camera sees a new state, the switcher:
1. connects the profile's Bluetooth device if it isn't active yet (AirPods),
   and waits for Windows to bring it up,
2. sets the profile's output / microphone as default,
3. disconnects the Bluetooth devices of the other profiles (release_bluetooth),
   so the AirPods go back to the phone when you take them off,
4. resumes playback if the switch paused it (resume_media).

Runs in a background thread: a Bluetooth connection takes a few seconds and must
not freeze the cursor.
"""
from __future__ import annotations

import threading
import time


def decide(scores: dict, profiles: dict, default_min_conf: float, blocked=()):
    """Picks the state to switch to from the k-NN scores.

    Profiles with their own (lower) `min_conf` are checked first: for AirPods, a
    doubt is enough to try, since they simply won't connect if they're in their
    case. Blocked labels (failed connection) are ignored and the remaining scores
    are renormalized. Returns (label, score) or (None, 0.0).
    """
    cands = {l: s for l, s in scores.items() if l not in blocked}
    total = sum(cands.values())
    if not total:
        return None, 0.0
    cands = {l: s / total for l, s in cands.items()}
    lenient = sorted((l for l in cands if "min_conf" in profiles.get(l, {})), key=lambda l: -cands[l])
    for l in lenient:
        if cands[l] >= float(profiles[l]["min_conf"]):
            return l, cands[l]
    best = max(cands, key=cands.get)
    return (best, cands[best]) if cands[best] >= default_min_conf else (None, 0.0)


class AudioSwitcher:
    def __init__(self, backend, audio_cfg: dict, log=print, on_fail=None):
        """backend: module with find_device, apply_profile, bt_connect, bt_disconnect, E_RENDER.
        on_fail(label): called (from the worker thread) when a Bluetooth profile did not connect."""
        self.b = backend
        self.on_fail = on_fail
        self.cfg = audio_cfg
        self.log = log
        self.profiles = audio_cfg.get("profiles", {})
        self.exclude = audio_cfg.get("exclude", [])
        self._lock = threading.Lock()
        self._pending: str | None = None
        self._busy = False
        self.thread: threading.Thread | None = None
        self.current: str | None = None        # last profile applied successfully
        self.nothing = audio_cfg.get("nothing", "none")   # the "wearing nothing" state
        self._alive_cache = (0.0, None)

    # ---- Bluetooth profiles: trust the connection, not the camera ----
    # The camera is good at noticing AirPods being put on, but often mistakes them for
    # "nothing" afterwards. Once they're connected, the Bluetooth link is the truth:
    # they disconnect by themselves when put back in their case.

    def _bt_output(self, label):
        p = self.profiles.get(label) or {}
        return p.get("output") if p.get("bluetooth") else None

    def bt_alive(self, now=None, ttl=2.0):
        """Is the current Bluetooth profile's device still connected? None if not applicable."""
        out = self._bt_output(self.current)
        if not out:
            return None
        now = time.monotonic() if now is None else now
        t, v = self._alive_cache
        if now - t > ttl:
            v = bool(self.b.find_device(out, self.b.E_RENDER, self.exclude))
            self._alive_cache = (now, v)
        return v

    def holds(self, label, now=None):
        """True if a switch to `label` must be ignored: the camera says "nothing" while
        the AirPods in use are still connected. Another device (headset) still wins."""
        return label == self.nothing and not self._busy and bool(self.bt_alive(now))

    def watch(self, now=None):
        """Call regularly: if the Bluetooth device in use disconnected by itself (back in
        its case), switch to "nothing". Returns that label when it happens."""
        if self._busy or self._bt_output(self.current) is None:
            return None
        if self.bt_alive(now) is False:
            self.log(f"[audio] {self._bt_output(self.current)} disconnected (back in the case?)")
            self._alive_cache = (0.0, None)
            self.switch(self.nothing)
            return self.nothing
        return None

    def plan(self, label: str) -> dict:
        prof = self.profiles.get(label) or {}
        connect = prof.get("output") if prof.get("bluetooth") else None
        disconnect = []
        if self.cfg.get("release_bluetooth", True):
            for other, p in self.profiles.items():
                out = p.get("output")
                if other != label and p.get("bluetooth") and out and out != connect:
                    disconnect.append(out)
        return {"profile": prof, "connect": connect, "disconnect": disconnect}

    def switch(self, label: str, block: bool = False):
        """Requests a switch; if one is already running, only the latest request is kept."""
        with self._lock:
            self._pending = label
            if self._busy:
                return
            self._busy = True
        self.thread = threading.Thread(target=self._worker, daemon=True, name="audio-switch")
        self.thread.start()
        if block:
            self.thread.join()

    def _worker(self):
        while True:
            with self._lock:
                label, self._pending = self._pending, None
                if label is None:
                    self._busy = False
                    return
            try:
                self._do(label)
            except Exception as e:
                self.log(f"[audio] error while switching to {label}: {e}")

    def _media_playing(self):
        fn = getattr(self.b, "media_playing", None)
        return fn() if fn else None

    def _do(self, label):
        p = self.plan(label)
        if not p["profile"]:
            return
        was_playing = self._media_playing() if self.cfg.get("resume_media", True) else None
        if p["connect"] and not self.b.find_device(p["connect"], self.b.E_RENDER, self.exclude):
            name = self.b.bt_connect(p["connect"], self.exclude)
            ok = False
            if not name:
                self.log(f"[audio] no paired device contains '{p['connect']}'")
            else:
                self.log(f"[audio] connecting {name}…")
                timeout = float(self.cfg.get("connect_timeout", 10))
                end = time.monotonic() + timeout
                while time.monotonic() < end:
                    if self.b.find_device(p["connect"], self.b.E_RENDER, self.exclude):
                        ok = True
                        break
                    time.sleep(0.5)
            if not ok:
                # most likely in their case: not worn after all -> let the caller fall back
                self.log(f"[audio] {p['connect']} did not connect (in their case?), falling back")
                if self.on_fail:
                    self.on_fail(label)
                return
        self.b.apply_profile(p["profile"], self.exclude, log=self.log)
        for out in p["disconnect"]:
            if self.b.find_device(out, self.b.E_RENDER, self.exclude):
                name = self.b.bt_disconnect(out, self.exclude)
                if name:
                    self.log(f"[audio] disconnected {name}")
        self.current = label
        self._alive_cache = (0.0, None)
        if was_playing:
            # some players (and the AirPods themselves) pause when the output changes
            time.sleep(float(self.cfg.get("resume_delay", 1.0)))
            if self._media_playing() is False and self.b.media_play():
                self.log("[audio] playback resumed")
