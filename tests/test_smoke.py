"""Smoke test of the main loop: fake webcam, fake MediaPipe models, simulated time.

Checks that everything works together (cursor, click, held gestures, headset detection)
without a webcam or Windows. pynput is replaced by a stub if it is not installed.
"""
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest

from test_logic import make_hand


def _stub_pynput():
    try:
        import pynput  # noqa: F401
        return
    except Exception:
        pass
    kb = types.ModuleType("pynput.keyboard")
    kb.Key = type("K", (), {"__getattr__": lambda s, n: n})()
    kb.Controller = kb.GlobalHotKeys = object
    ms = types.ModuleType("pynput.mouse")
    ms.Button = NS(left="l", right="r", middle="m")
    ms.Controller = object
    root = types.ModuleType("pynput")
    root.keyboard, root.mouse = kb, ms
    sys.modules.update({"pynput": root, "pynput.keyboard": kb, "pynput.mouse": ms})


def _script(n):
    if n < 30:
        return make_hand(dx=0.001 * n, dy=0.2)                         # pointing below the face: cursor
    if n < 33:
        return make_hand(pinch=True, dy=0.2)                            # pinch: click
    if n < 60:
        return make_hand(index=False, gesture="Thumb_Up")               # thumb up held
    if n < 90:
        return make_hand(dx=0.05)                                       # index on the lips: 🤫
    return make_hand(index=True, middle=True, ring=True, pinky=True, gesture="Open_Palm")


@pytest.fixture
def app_run(monkeypatch, tmp_path):
    _stub_pynput()
    import gesturedesk.app as A
    from gesturedesk.wearables import KnnClassifier

    frames = {"n": 0}

    class Rec:
        def recognize_for_video(self, img, ts):
            h = _script(frames["n"])
            frames["n"] += 1
            return NS(hand_landmarks=[[NS(x=x, y=y, z=z) for x, y, z in h.pts]],
                      handedness=[[NS(category_name="Right")]],
                      gestures=[[NS(category_name=h.gesture, score=h.gesture_score)]])

    class Face:  # face right above the hand (mouth close to the index tip)
        def detect_for_video(self, img, ts):
            kps = [NS(x=x, y=y) for x, y in
                   [(.45, .3), (.55, .3), (.5, .35), (.5, .42), (.38, .35), (.62, .35)]]
            return NS(detections=[NS(bounding_box=NS(origin_x=250, origin_y=100, width=140, height=160),
                                     keypoints=kps)])

    class Emb:
        def __init__(self, p):
            pass

        def features(self, crops):
            assert all(c is None or c.flags["C_CONTIGUOUS"] for c in crops)
            v = np.ones(8, np.float32)
            return v / np.linalg.norm(v)

    class Cap:
        def set(self, *a):
            pass

        def get(self, prop):
            return 30.0

        def isOpened(self):
            return True

        def read(self):
            if frames["n"] > 120:
                app.quit = True
            return True, np.zeros((480, 640, 3), np.uint8)

        def release(self):
            pass

    mouse_log = []
    monkeypatch.setattr(A.vision.GestureRecognizer, "create_from_options", staticmethod(lambda o: Rec()))
    monkeypatch.setattr(A, "make_face_detector", lambda p: Face())
    monkeypatch.setattr(A, "Embedder", Emb)
    monkeypatch.setattr(A.cv2, "VideoCapture", lambda *a: Cap())
    monkeypatch.setattr(A, "Mouse", lambda: NS(get=lambda: (960, 540), move=lambda x, y: None,
                                               press=lambda b: mouse_log.append(("press", b)),
                                               release=lambda b: mouse_log.append(("release", b)),
                                               scroll=lambda n: None))
    clk = [0.0]

    def fake_monotonic():
        clk[0] += 0.033  # ~30 fps
        return clk[0]

    from gesturedesk.config import load_config
    cfg = load_config(A.ROOT / "config.yaml")
    cfg["preview"] = False
    cfg["gestures"]["enabled"] = True   # the smoke test exercises the gestures too
    cfg["voice"]["enabled"] = False     # no microphone here
    cfg["record"] = str(tmp_path / "session.csv")   # also exercises the recorder
    app = A.App(cfg, {"gesture": "x", "face": "y", "embedder": "z"})
    app.start_hotkeys = lambda: None
    ran = []
    app.runner.run = lambda name, spec: ran.append(name)
    knn = KnnClassifier()
    knn.add(np.ones(8, np.float32) / np.sqrt(8), "headset")
    knn.add(-np.ones(8, np.float32) / np.sqrt(8), "none")
    app.knn = knn
    monkeypatch.setattr(A.time, "monotonic", fake_monotonic)
    app.run()
    return app, ran, mouse_log


def test_loop_end_to_end(app_run):
    app, ran, mouse_log = app_run
    assert ("press", "left") in mouse_log and ("release", "left") in mouse_log
    assert ran.count("Thumb_Up") >= 3       # held + repeats
    assert "Open_Palm" in ran
    assert app.wear.state == "headset"


def test_wear_confidence_is_a_probability(app_run):
    app, _, _ = app_run
    _, conf = app.wear_pred
    assert 0.0 <= conf <= 1.0


def test_shh_only_with_index_alone(app_run):
    # 🤫 fires when pointing the index at the mouth, but not with an open hand in front of the face
    _, ran, _ = app_run
    assert ran.count("shh") == 1


def test_failed_bluetooth_label_is_blocked(app_run):
    import gesturedesk.app as A
    app, _, _ = app_run
    app._audio_failed("headset")
    assert app.wear.state is None
    assert app.bt_blocked["headset"] > A.time.monotonic()


def test_cursor_frozen_in_front_of_the_face(app_run):
    app, _, _ = app_run
    face = app.face.detect_for_video(None, 0).detections[0]
    assert app.over_face(make_hand(), face)                 # index in front of the face
    assert not app.over_face(make_hand(dy=0.2), face)       # pointing below the face


def test_session_recorded_and_replayable(app_run):
    from gesturedesk.replay import cursor_kwargs_from_config, load, summarize
    app, _, _ = app_run
    frames = load(app.cfg["record"])
    assert len(frames) > 100 and any(f[1] for f in frames)
    stats = summarize(frames, cursor_kwargs_from_config(app.cfg["cursor"]))
    assert stats["clicks"] >= 1


def test_face_box_scaled_back_to_full_frame():
    import gesturedesk.app as A
    det = NS(bounding_box=NS(origin_x=100, origin_y=50, width=80, height=90), keypoints=[NS(x=0.5, y=0.5)])
    f = A.best_face(NS(detections=[det]), scale=2.0)
    assert (f.bounding_box.origin_x, f.bounding_box.width) == (200, 160)
    assert f.keypoints[0].x == 0.5                       # keypoints are normalized: unchanged
    assert A.best_face(NS(detections=[det])) is det


def test_gestures_off_by_default_skip_hand_detection():
    from gesturedesk.config import load_config
    import gesturedesk.app as A
    assert load_config(A.ROOT / "config.yaml")["gestures"]["enabled"] is False
