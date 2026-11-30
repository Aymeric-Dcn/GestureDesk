"""AudioSwitcher tests with a fake Windows audio backend."""
import threading
import time

from gesturedesk.audio import AudioSwitcher, decide

PROFILES = {
    "none": {"output": "Haut-parleurs (Realtek", "input": "UGREEN"},
    "headset": {"output": "Kraken", "input": "Kraken"},
    "airpods": {"output": "AirPods", "bluetooth": True},
}


class FakeBackend:
    """Kraken and Realtek are wired; AirPods are paired and become active 1 s after connect."""
    E_RENDER = 0

    def __init__(self, airpods_connected=False, airpods_paired=True, in_case=False):
        self.in_case = in_case  # in their case: the connect command is sent but nothing happens
        self.active = {"Haut-parleurs (Realtek(R) Audio)", "Haut-parleurs (Razer Kraken V3 HyperSense)"}
        self.paired = {"Écouteurs (AirPods d'Aymeric)"} if airpods_paired else set()
        if airpods_connected:
            self.active |= self.paired
        self.calls = []
        self.default = None
        self.playing = None  # None = no media info (like when winrt is missing)
        self.pause_on_switch = False
        self._clock = 0.0

    def _match(self, names, m, exclude=()):
        return next((n for n in sorted(names) if m.lower() in n.lower()
                     and not any(x.lower() in n.lower() for x in exclude)), None)

    def find_device(self, m, flow=0, exclude=()):
        n = self._match(self.active, m, exclude)
        return (n, n) if n else None

    def bt_connect(self, m, exclude=()):
        n = self._match(self.paired, m, exclude)
        self.calls.append(("connect", n))
        if n and not self.in_case:
            threading.Timer(0.3, lambda: self.active.add(n)).start()
        return n

    def bt_disconnect(self, m, exclude=()):
        n = self._match(self.paired, m, exclude)
        self.calls.append(("disconnect", n))
        self.active.discard(n)
        return n

    def apply_profile(self, prof, exclude=(), log=print):
        found = self.find_device(prof["output"], 0, exclude)
        self.calls.append(("default", found[1] if found else None))
        self.default = found[1] if found else None
        if self.pause_on_switch and self.playing:
            self.playing = False

    def media_playing(self):
        return self.playing

    def media_play(self):
        self.calls.append(("play", None))
        self.playing = True
        return True


def make(backend, on_fail=None, **cfg):
    logs = []
    return AudioSwitcher(backend, {"profiles": PROFILES, "exclude": ["Hands-Free"],
                                   "connect_timeout": 3, **cfg}, log=logs.append, on_fail=on_fail), logs


def test_plan():
    sw, _ = make(FakeBackend())
    assert sw.plan("airpods")["connect"] == "AirPods"
    assert sw.plan("headset") == {"profile": PROFILES["headset"], "connect": None, "disconnect": ["AirPods"]}
    sw2, _ = make(FakeBackend(), release_bluetooth=False)
    assert sw2.plan("headset")["disconnect"] == []


def test_airpods_get_connected_before_switching():
    b = FakeBackend(airpods_connected=False)
    sw, logs = make(b)
    sw.switch("airpods", block=True)
    assert b.calls[0] == ("connect", "Écouteurs (AirPods d'Aymeric)")
    assert b.default == "Écouteurs (AirPods d'Aymeric)"   # waited for the connection
    assert any("connecting" in l for l in logs)


def test_no_reconnect_when_already_connected():
    b = FakeBackend(airpods_connected=True)
    sw, _ = make(b)
    sw.switch("airpods", block=True)
    assert ("connect", "Écouteurs (AirPods d'Aymeric)") not in b.calls


def test_airpods_released_when_switching_to_headset():
    b = FakeBackend(airpods_connected=True)
    sw, _ = make(b)
    sw.switch("headset", block=True)
    assert b.calls == [("default", "Haut-parleurs (Razer Kraken V3 HyperSense)"),
                       ("disconnect", "Écouteurs (AirPods d'Aymeric)")]  # new default first, then release


def test_unpaired_airpods_do_not_crash():
    b = FakeBackend(airpods_paired=False)
    failed = []
    sw, logs = make(b, on_fail=failed.append)
    sw.switch("airpods", block=True)
    assert b.default is None and any("no paired device" in l for l in logs)
    assert failed == ["airpods"]


def test_airpods_in_case_fall_back():
    b = FakeBackend(in_case=True)
    failed = []
    sw, logs = make(b, on_fail=failed.append, connect_timeout=1)
    b.default = "Haut-parleurs (Realtek(R) Audio)"
    sw.switch("airpods", block=True)
    assert failed == ["airpods"]
    assert b.default == "Haut-parleurs (Realtek(R) Audio)"   # untouched
    assert not any(c[0] == "disconnect" for c in b.calls)


LENIENT = {**PROFILES, "airpods": {**PROFILES["airpods"], "min_conf": 0.3}}


def test_decide_doubt_is_enough_for_airpods():
    assert decide({"none": 0.6, "airpods": 0.4}, LENIENT, 0.6) == ("airpods", 0.4)
    assert decide({"none": 0.8, "airpods": 0.2}, LENIENT, 0.6) == ("none", 0.8)
    assert decide({"headset": 0.95, "none": 0.05}, LENIENT, 0.6) == ("headset", 0.95)
    assert decide({"none": 0.5, "headset": 0.5}, LENIENT, 0.6) == (None, 0.0)   # real doubt, no AirPods: wait


def test_decide_ignores_blocked_and_renormalizes():
    label, score = decide({"none": 0.55, "airpods": 0.45}, LENIENT, 0.6, blocked={"airpods"})
    assert label == "none" and abs(score - 1.0) < 1e-9


def test_only_latest_request_is_kept():
    b = FakeBackend()
    sw, _ = make(b)
    sw.switch("airpods")          # slow (Bluetooth connection)
    time.sleep(0.05)
    sw.switch("headset")          # queued
    sw.switch("none")             # replaces "headset"
    sw.thread.join(timeout=5)
    while sw._busy:
        time.sleep(0.05)
    defaults = [c[1] for c in b.calls if c[0] == "default"]
    assert defaults == ["Écouteurs (AirPods d'Aymeric)", "Haut-parleurs (Realtek(R) Audio)"]


def test_playback_resumed_when_switch_paused_it():
    b = FakeBackend()
    b.playing, b.pause_on_switch = True, True
    sw, logs = make(b, resume_delay=0.01)
    sw.switch("none", block=True)
    assert ("play", None) in b.calls and b.playing
    assert any("resumed" in l for l in logs)


def test_no_resume_if_nothing_was_playing():
    b = FakeBackend()
    b.playing = False
    sw, _ = make(b, resume_delay=0.01)
    sw.switch("headset", block=True)
    assert ("play", None) not in b.calls


def test_no_resume_when_disabled_or_still_playing():
    b = FakeBackend()
    b.playing, b.pause_on_switch = True, True
    sw, _ = make(b, resume_delay=0.01, resume_media=False)
    sw.switch("none", block=True)
    assert ("play", None) not in b.calls
    b2 = FakeBackend()
    b2.playing = True                 # player kept playing by itself
    sw2, _ = make(b2, resume_delay=0.01)
    sw2.switch("none", block=True)
    assert ("play", None) not in b2.calls


def test_connected_airpods_ignore_the_cameras_none():
    b = FakeBackend(airpods_connected=True)
    sw, _ = make(b)
    sw.switch("airpods", block=True)
    assert sw.current == "airpods"
    assert sw.holds("none", now=100.0)           # camera says nothing, AirPods still connected
    assert not sw.holds("headset", now=100.0)    # the headset still wins


def test_airpods_back_in_case_switch_to_none():
    b = FakeBackend(airpods_connected=True)
    sw, logs = make(b)
    sw.switch("airpods", block=True)
    assert sw.watch(now=100.0) is None                       # still connected
    b.active.discard("Écouteurs (AirPods d'Aymeric)")         # put back in the case
    assert sw.watch(now=103.0) == "none"
    sw.thread.join(timeout=5)
    assert b.default == "Haut-parleurs (Realtek(R) Audio)"
    assert any("back in the case" in l for l in logs)
    assert not sw.holds("none", now=110.0)


def test_no_hold_for_wired_profiles():
    b = FakeBackend()
    sw, _ = make(b)
    sw.switch("headset", block=True)
    assert not sw.holds("none", now=100.0) and sw.watch(now=100.0) is None
