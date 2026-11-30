from gesturedesk.voice.assistant import Assistant


class Rec:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def f(*a):
            self.calls.append((name,) + a)
            return {"get_volume": 40, "media_pause": True, "media_play": True}.get(name)
        return f


class Clock:
    t = 100.0

    def __call__(self):
        return self.t


def make():
    sp, be, ru, sw, hk = Rec(), Rec(), Rec(), Rec(), []
    clk = Clock()
    a = Assistant({"apps": {"spotify": "echo spotify"}}, speaker=sp, backend=be, runner=ru, switcher=sw,
                  hooks={"gestures": lambda on: hk.append(on)}, log=lambda *_: None, clock=clk)
    return a, sp, be, ru, sw, hk, clk


def said(sp):
    return [c[1] for c in sp.calls if c[0] == "say"]


def test_not_for_jarvis():
    a, sp, be, *_ = make()
    assert a.handle_text("mets le volume à 30") is None
    assert be.calls == [] and sp.calls == []


def test_volume_and_answer():
    a, sp, be, *_ = make()
    assert a.handle_text("Jarvis, mets le volume à 30.").name == "volume_set"
    assert ("set_volume", 30) in be.calls and said(sp) == ["Volume 30"]
    a.handle_text("Jarvis baisse le son")
    assert ("set_volume", 30) in be.calls[-1:]            # 40 - 10


def test_wake_only_then_follow_up():
    a, sp, be, ru, sw, hk, clk = make()
    assert a.handle_text("Jarvis ?").name == "wake_only"
    assert said(sp) == ["Oui ?"]
    clk.t += 3
    assert a.handle_text("mets le casque").name == "audio_device"     # no wake word needed
    assert ("switch", "headset") in sw.calls
    clk.t += 3
    assert a.handle_text("mets les AirPods") is None                  # follow-up window closed


def test_follow_up_expires():
    a, sp, be, ru, sw, hk, clk = make()
    a.handle_text("Jarvis")
    clk.t += 10
    assert a.handle_text("pause") is None


def test_media_uses_media_session_first():
    a, sp, be, ru, *_ = make()
    a.handle_text("Jarvis pause")
    assert ("media_pause",) in be.calls and ru.calls == []
    a.handle_text("Jarvis musique suivante")
    assert ("press_combo", "media_next") in ru.calls


def test_gestures_hook_and_unknown():
    a, sp, be, ru, sw, hk, _ = make()
    a.handle_text("Jarvis active les gestes")
    assert hk == [True]
    a.handle_text("Jarvis raconte une blague")
    assert said(sp)[-1] == "Je n'ai pas compris"
