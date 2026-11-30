"""Logic tests (no webcam, no models): python -m pytest tests"""
import numpy as np

from gesturedesk.filters import OneEuro2D
from gesturedesk.hand import CursorController, GestureEngine, HandFrame, ModeTracker
from gesturedesk.wearables import KnnClassifier, Presence, StableState


def make_hand(index=True, middle=False, ring=False, pinky=False, thumb_down=False, pinch=False,
              dx=0.0, dy=0.0, gesture="None", score=0.9):
    """Synthetic hand (640x480 image, normalized coordinates)."""
    pts = [(0.0, 0.0, 0.0)] * 21
    wrist = (0.5, 0.8)
    pts[0] = (wrist[0] + dx, wrist[1] + dy, 0.0)
    xs = {"index": 0.44, "middle": 0.49, "ring": 0.54, "pinky": 0.59}
    base = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
    state = {"index": index, "middle": middle, "ring": ring, "pinky": pinky}
    for f, b in base.items():
        x, mcp_y = xs[f], 0.62
        pts[b] = (x + dx, mcp_y + dy, 0)
        if state[f]:
            pts[b + 1] = (x + dx, mcp_y - 0.06 + dy, 0)
            pts[b + 2] = (x + dx, mcp_y - 0.11 + dy, 0)
            pts[b + 3] = (x + dx, mcp_y - 0.16 + dy, 0)
        else:
            pts[b + 1] = (x + dx, mcp_y - 0.05 + dy, 0)
            pts[b + 2] = (x + dx, mcp_y - 0.02 + dy, 0)
            pts[b + 3] = (x + dx, mcp_y + 0.02 + dy, 0)
    # thumb: raised (finger gun) or lowered against the index (trigger)
    pts[1] = (0.45 + dx, 0.75 + dy, 0)
    pts[2] = (0.41 + dx, 0.70 + dy, 0)
    pts[3] = (0.39 + dx, 0.64 + dy, 0) if not thumb_down else (0.42 + dx, 0.62 + dy, 0)
    pts[4] = (0.36 + dx, 0.55 + dy, 0) if not thumb_down else (0.435 + dx, 0.585 + dy, 0)
    if pinch:  # thumb tip touching the index tip
        ix, iy, _ = pts[8]
        pts[4] = (ix + 0.006, iy + 0.01, 0)
    return HandFrame(pts, "Right", gesture, score, 640, 480)


class FakeMouse:
    def __init__(self):
        self.log, self.pos = [], (960, 540)

    def get(self):
        return self.pos

    def move(self, x, y):
        self.pos = (x, y)

    def press(self, b):
        self.log.append(("press", b, self.pos))

    def release(self, b):
        self.log.append(("release", b, self.pos))

    def scroll(self, n):
        self.log.append(("scroll", n))


def test_modes():
    assert make_hand().raw_mode() == "cursor"
    assert make_hand(middle=True).raw_mode() == "scroll"
    assert make_hand(index=True, middle=True, ring=True, pinky=True).raw_mode() == "none"
    assert make_hand(index=False).raw_mode() == "none"


def test_trigger_values():
    up, down = make_hand().trigger, make_hand(thumb_down=True).trigger
    assert up > 0.55 > 0.38 > down, (up, down)


def test_pinch_values():
    apart, pinched = make_hand().pinch, make_hand(pinch=True).pinch
    assert apart > 0.45 > 0.30 > pinched, (apart, pinched)
    assert make_hand(thumb_down=True).pinch > 0.45   # thumb resting on the index side is not a click


def test_mode_kept_while_pinching():
    curled = make_hand(index=False, pinch=True)
    assert curled.raw_mode() == "none"
    assert curled.raw_mode(keep="cursor") == "cursor"
    assert make_hand(index=False, ring=True, pinky=True).raw_mode(keep="cursor") == "none"


def test_mode_tracker_debounce():
    m = ModeTracker(frames=3)
    assert [m.update(x) for x in ["cursor", "none", "cursor", "cursor", "cursor"]][-1] == "cursor"
    assert m.update("none") == "cursor"


def _point(c, t, n=5, **kw):
    for _ in range(n):
        c.update(make_hand(**kw), "cursor", t)
        t += 0.033
    return t


def test_tap_is_a_left_click_where_aimed():
    mouse = FakeMouse()
    c = CursorController(mouse, 1920, 1080)
    t = _point(c, 0.0)
    aimed = mouse.pos
    c.update(make_hand(pinch=True), "cursor", t)              # pinch: nothing pressed yet
    assert not any(e[0] == "press" for e in mouse.log)
    c.update(make_hand(pinch=True), "cursor", t + 0.1)
    assert mouse.pos == aimed                                  # frozen, even if the tip moved
    c.update(make_hand(), "cursor", t + 0.2)                   # release
    assert [e[:2] for e in mouse.log] == [("press", "left"), ("release", "left")]
    assert mouse.log[0][2] == aimed


def test_pinch_and_move_is_a_drag_without_jump():
    mouse = FakeMouse()
    c = CursorController(mouse, 1920, 1080, region=(0.2, 0.2, 0.8, 0.8))
    t = _point(c, 0.0)
    start = mouse.pos
    c.update(make_hand(pinch=True), "cursor", t)
    c.update(make_hand(pinch=True, dx=0.06), "cursor", t + 0.1)    # the whole hand moves
    assert mouse.log[-1][:2] == ("press", "left") and mouse.log[-1][2] == start
    c.update(make_hand(pinch=True, dx=0.08), "cursor", t + 0.2)
    assert mouse.pos[0] > start[0]                                  # dragging to the right
    assert mouse.pos[0] - start[0] < 0.08 / 0.6 * 1920 + 5          # no jump from the pinch offset
    c.update(make_hand(dx=0.08), "cursor", t + 0.3)
    assert mouse.log[-1][:2] == ("release", "left")


def test_natural_long_pinch_is_still_a_left_click():
    # recorded session: natural clicks lasted 0.8-1.9 s
    mouse = FakeMouse()
    c = CursorController(mouse, 1920, 1080)
    t = _point(c, 0.0)
    for i in range(57):                                             # 1.9 s pinched
        c.update(make_hand(pinch=True), "cursor", t + i * 0.033)
    c.update(make_hand(), "cursor", t + 2.0)
    assert [e[:2] for e in mouse.log] == [("press", "left"), ("release", "left")]


def test_pinch_held_still_is_a_right_click():
    mouse = FakeMouse()
    c = CursorController(mouse, 1920, 1080, right_hold=0.8)
    t = _point(c, 0.0)
    for i in range(30):                                             # ~1 s pinched, still
        c.update(make_hand(pinch=True), "cursor", t + i * 0.033)
    assert [e[:2] for e in mouse.log] == [("press", "right"), ("release", "right")]
    c.update(make_hand(), "cursor", t + 1.2)                         # release: no extra left click
    assert not any(e[1] == "left" for e in mouse.log)


def test_no_scroll_mode_while_pinching():
    assert make_hand(middle=True).raw_mode() == "scroll"
    assert make_hand(middle=True, pinch=True).raw_mode() == "cursor"
    assert make_hand(middle=True, pinch=True).raw_mode(keep="scroll") == "cursor"


def test_scroll_mode_never_clicks():
    mouse = FakeMouse()
    c = CursorController(mouse, 1920, 1080)
    for i in range(20):
        c.update(make_hand(middle=True, pinch=i % 2 == 0), "scroll", i * 0.05)
    assert not any(e[0] in ("press", "release") for e in mouse.log)


def test_thumb_click_still_available():
    mouse = FakeMouse()
    c = CursorController(mouse, 1920, 1080, click="thumb", anchor="knuckle", press_th=0.38, release_th=0.55)
    c.update(make_hand(), "cursor", 0)
    c.update(make_hand(thumb_down=True), "cursor", 0.033)
    assert mouse.log[-1][:2] == ("press", "left")


def test_relative_click_lands_where_aimed():
    mouse = FakeMouse()
    c = CursorController(mouse, 1920, 1080, relative=True)
    t = 0.0
    for i in range(6):
        c.update(make_hand(dx=0.005 * i), "cursor", t)
        t += 0.033
    aimed = mouse.pos
    c.update(make_hand(pinch=True, dx=0.025), "cursor", t)    # fingertip jerks while pinching
    c.update(make_hand(dx=0.025), "cursor", t + 0.1)
    assert mouse.log[0][:2] == ("press", "left")
    assert abs(mouse.log[0][2][0] - aimed[0]) <= 40


def test_relative_cursor_no_jump_and_acceleration():
    mouse = FakeMouse()
    c = CursorController(mouse, 1920, 1080, relative=True)
    c.update(make_hand(dx=0.3), "cursor", 0.0)
    assert mouse.pos == (960, 540)                   # entering cursor mode: no jump
    c.update(make_hand(dx=0.31), "cursor", 0.033)    # slow move
    slow = mouse.pos[0] - 960
    assert slow > 0
    c.lift()
    mouse.pos = (960, 540)
    c.update(make_hand(dx=0.3), "cursor", 1.0)
    c.update(make_hand(dx=0.40), "cursor", 1.033)    # 10x the distance in the same time
    fast = mouse.pos[0] - 960
    assert fast > 10 * slow                           # acceleration


def test_relative_cursor_lift_and_clamp():
    mouse = FakeMouse()
    c = CursorController(mouse, 1920, 1080, relative=True)
    for i in range(20):
        c.update(make_hand(dx=0.03 * i), "cursor", i * 0.033)
    assert mouse.pos[0] == 1919                       # clamped to the screen
    c.lift()                                          # hand goes back left without moving the cursor
    c.update(make_hand(dx=-0.3), "cursor", 2.0)
    assert mouse.pos[0] == 1919


def test_scroll_never_moves_cursor():
    mouse = FakeMouse()
    c = CursorController(mouse, 1920, 1080, relative=True)
    c.update(make_hand(), "cursor", 0.0)
    for i in range(10):
        c.update(make_hand(middle=True, dy=0.03 * i), "scroll", 0.1 + i * 0.033)
    c.update(make_hand(dy=0.3), "cursor", 1.0)         # back to cursor mode, hand much lower
    assert mouse.pos == (960, 540)


def test_scroll_drag_mode():
    mouse = FakeMouse()
    c = CursorController(mouse, 1920, 1080, scroll_mode="drag")
    for i in range(10):
        c.update(make_hand(middle=True, dy=-0.02 * i), "scroll", i * 0.03)   # hand moving up
    ticks = sum(e[1] for e in mouse.log if e[0] == "scroll")
    assert ticks <= -8                       # inverted by default: hand up = scroll down, and fast
    mouse2 = FakeMouse()
    c2 = CursorController(mouse2, 1920, 1080, scroll_mode="drag", scroll_invert=False)
    for i in range(10):
        c2.update(make_hand(middle=True, dy=-0.02 * i), "scroll", i * 0.03)
    assert sum(e[1] for e in mouse2.log if e[0] == "scroll") >= 8


def _scroll_ticks(offset, seconds=1.0, **kw):
    mouse = FakeMouse()
    c = CursorController(mouse, 1920, 1080, **kw)
    c.update(make_hand(middle=True), "scroll", 0.0)                      # starting point
    t = 0.0
    while t < seconds:
        t += 0.033
        c.update(make_hand(middle=True, dy=-offset), "scroll", t)        # hand held above the start
    return sum(e[1] for e in mouse.log if e[0] == "scroll")


def test_scroll_rate_joystick():
    assert _scroll_ticks(0.01) == 0                       # inside the dead zone: nothing
    small, big = _scroll_ticks(0.05), _scroll_ticks(0.12)
    assert -8 <= small <= -3                              # small offset: a few notches per second
    assert big < 2 * small                                # bigger offset: faster (more negative)
    assert _scroll_ticks(0.05, scroll_invert=False) > 0   # direction
    assert abs(_scroll_ticks(0.05, seconds=3.0)) > 2.5 * abs(small)   # keeps scrolling while held


def test_absolute_recenter_small_zone():
    mouse = FakeMouse()
    c = CursorController(mouse, 1920, 1080, region=(0.35, 0.35, 0.65, 0.65), anchor="knuckle")
    h = make_hand(dy=0.1)
    region = c.recenter(h)
    assert abs((region[2] - region[0]) - 0.3) < 1e-6
    c.update(h, "cursor", 0.0)
    assert abs(mouse.pos[0] - 960) <= 2 and abs(mouse.pos[1] - 540) <= 2     # hand = screen centre
    c.update(make_hand(dx=0.15, dy=0.1), "cursor", 1.0)                      # 15 % of the image
    assert mouse.pos[0] >= 1915                                              # = to the right edge
    edge = c.recenter(make_hand(dx=0.5, dy=-0.5))                            # zone kept inside the image
    assert edge[2] <= 1.0 and edge[1] >= 0.0


def test_hold_and_repeat():
    cfg = {"Thumb_Up": {"hold": 0.4, "repeat": 0.1}, "Open_Palm": {"hold": 0.6}}
    g = GestureEngine(cfg)
    h = make_hand(index=False, gesture="Thumb_Up")
    fired = [t for t in np.arange(0, 1.0, 0.033) if g.update(h, t)]
    assert fired[0] >= 0.4 and 5 <= len(fired) <= 7


def test_pointer_gestures_never_shortcuts():
    g = GestureEngine({"Pointing_Up": {"hold": 0.1}})
    h = make_hand(gesture="Pointing_Up")
    assert not any(g.update(h, t) for t in np.arange(0, 1, 0.03))


def test_swipe():
    g = GestureEngine({"Open_Palm": {"hold": 0.6}, "swipe_right": {}})
    evs = []
    for i in range(10):
        h = make_hand(index=True, middle=True, ring=True, pinky=True, gesture="Open_Palm", dx=0.04 * i)
        evs += g.update(h, i * 0.033)
    assert evs == ["swipe_right"]


def test_knn_and_stable_state():
    rng = np.random.default_rng(0)
    centers = {l: rng.normal(size=64) for l in ("none", "headset", "airpods")}
    knn = KnnClassifier(k=5)
    for l, c in centers.items():
        for _ in range(20):
            v = c + 0.3 * rng.normal(size=64)
            knn.add((v / np.linalg.norm(v)).astype(np.float32), l)
    q = centers["airpods"] + 0.3 * rng.normal(size=64)
    lab, conf = knn.predict((q / np.linalg.norm(q)).astype(np.float32))
    assert lab == "airpods" and conf > 0.6

    s = StableState(confirm=2.0, min_conf=0.6)
    assert s.update("headset", 0.9, 0) is None
    assert s.update("headset", 0.9, 1.0) is None
    assert s.update("headset", 0.9, 2.1) == "headset"
    assert s.update("none", 0.9, 2.5) is None and s.update("headset", 0.9, 3) is None  # flicker ignored
    assert s.state == "headset"


def test_knn_roundtrip(tmp_path):
    k = KnnClassifier()
    k.add(np.ones(4, np.float32) / 2, "a")
    k.add(-np.ones(4, np.float32) / 2, "b")
    k.save(tmp_path / "s.npz")
    k2 = KnnClassifier.load(tmp_path / "s.npz")
    assert k2.y == ["a", "b"] and k2.ready


def test_presence():
    p = Presence(away_after=10)
    p.last_seen = 0
    assert p.update(False, 5) is None
    assert p.update(False, 11) == "away"
    assert p.update(True, 12) == "back"


def test_one_euro_smooths():
    f = OneEuro2D(min_cutoff=1.0, beta=0.0)
    rng = np.random.default_rng(1)
    out = [f(100 + rng.normal(scale=5), 100, i / 30)[0] for i in range(60)]
    assert np.std(out[20:]) < 3


def test_knn_scores_sum_to_one():
    k = KnnClassifier(k=3)
    for v, l in [([1, 0], "a"), ([0.9, 0.1], "a"), ([0, 1], "b")]:
        v = np.array(v, np.float32)
        k.add(v / np.linalg.norm(v), l)
    s = k.scores(np.array([1, 0], np.float32))
    assert set(s) == {"a", "b"} and abs(sum(s.values()) - 1) < 1e-6 and s["a"] > s["b"]
    assert k.predict(np.array([1, 0], np.float32))[0] == "a"


def test_index_up():
    assert make_hand().index_up
    assert not make_hand(index=False).index_up


def test_white_ratio_and_tight_ear_crops():
    from gesturedesk.wearables import head_crops, white_ratio
    img = np.zeros((720, 1280, 3), np.uint8)
    img[400:430, 500:515] = 255                       # a small white "AirPod" under the right ear
    box = (500, 250, 280, 320)                        # x, y, w, h
    kps = [(0, 0)] * 4 + [(505, 380), (775, 380)]     # ear keypoints
    head, right, left = head_crops(img, box, kps)
    assert right.shape[0] < 0.6 * box[2] and right.shape[1] < 0.4 * box[2]   # tight crops
    assert white_ratio(right) > 0.02 and white_ratio(left) == 0.0   # ~3 % (was ~1 % with the old crops)
    assert white_ratio(None) == 0.0


def test_samples_from_older_feature_version_are_ignored(tmp_path):
    p = tmp_path / "old.npz"
    np.savez_compressed(p, X=np.ones((2, 4), np.float32), y=np.array(["a", "b"]))   # no version = v1
    k = KnnClassifier.load(p)
    assert k.stale and not k.ready
    k2 = KnnClassifier()
    k2.add(np.ones(4, np.float32) / 2, "a")
    k2.add(-np.ones(4, np.float32) / 2, "b")
    k2.save(tmp_path / "new.npz")
    k3 = KnnClassifier.load(tmp_path / "new.npz")
    assert not k3.stale and k3.ready


def _hidden_signal_dataset(n=40, d=300, seed=0):
    """3 states told apart by 4 small 'ear' dims, buried under big nuisance variations
    (hair, lighting, background) shared by every state."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label, sig in (("none", 0.0), ("airpods", 1.0), ("headset", 3.0)):
        for _ in range(n):
            v = rng.normal(scale=3.0, size=d)            # nuisance
            v[:4] = sig + rng.normal(scale=0.3, size=4)  # the actual signal
            X.append((v / np.linalg.norm(v)).astype(np.float32))
            y.append(label)
    return X, y


def test_linear_beats_knn_when_signal_is_small():
    from gesturedesk.wearables import LinearClassifier
    X, y = _hidden_signal_dataset()
    knn, lin = KnnClassifier(), LinearClassifier()
    for x, l in zip(X, y):
        knn.add(x, l)
        lin.add(x, l)
    acc_knn, _ = knn.cross_validate()
    acc_lin, conf = lin.cross_validate()
    assert acc_lin > 0.9 and acc_lin > acc_knn + 0.2, (acc_lin, acc_knn)
    assert conf[("none", "airpods")] <= 2


def test_linear_scores_and_roundtrip(tmp_path):
    from gesturedesk.wearables import LinearClassifier
    X, y = _hidden_signal_dataset(n=15)
    lin = LinearClassifier()
    for x, l in zip(X, y):
        lin.add(x, l)
    s = lin.scores(X[0])
    assert set(s) == {"none", "airpods", "headset"} and abs(sum(s.values()) - 1) < 1e-6
    assert max(s, key=s.get) == "none"
    lin.save(tmp_path / "s.npz")
    lin2 = LinearClassifier.load(tmp_path / "s.npz")
    assert lin2.predict(X[-1])[0] == "headset"


def test_evaluate_report():
    import sys
    from gesturedesk.wearables import LinearClassifier
    if "pynput" not in sys.modules:   # app imports pynput through actions
        from test_smoke import _stub_pynput
        _stub_pynput()
    from gesturedesk.app import evaluate
    X, y = _hidden_signal_dataset(n=15)
    lin = LinearClassifier()
    for x, l in zip(X, y):
        lin.add(x, l)
    txt = evaluate(lin, ["none", "headset", "airpods"])
    assert "Estimated accuracy" in txt and "airpods" in txt


def test_scroll_start_point_reset_between_scrolls():
    # scroll with the hand high, stop (other gesture), scroll again lower down:
    # the second scroll must start from its own point, not from the first one
    mouse = FakeMouse()
    c = CursorController(mouse, 1920, 1080)
    for i in range(10):
        c.update(make_hand(middle=True, dy=-0.15), "scroll", i * 0.033)
    c.end_scroll()                                        # hand left scroll mode
    mouse.log.clear()
    for i in range(30):
        c.update(make_hand(middle=True, dy=0.05), "scroll", 1.0 + i * 0.033)   # held still
    assert sum(e[1] for e in mouse.log if e[0] == "scroll") == 0


def test_zone_matches_recorded_square():
    # recorded session: the fingertip square spanned ~16 % x 10 % of the image
    mouse = FakeMouse()
    c = CursorController(mouse, 1920, 1080, region=(0.42, 0.45, 0.58, 0.55), follow=False)
    c.recenter(make_hand())
    xs, ys = [], []
    for i, (dx, dy) in enumerate([(-0.08, -0.05), (0.08, -0.05), (0.08, 0.05), (-0.08, 0.05)]):
        c.lift()
        c.update(make_hand(dx=dx, dy=dy), "cursor", float(i))
        xs.append(mouse.pos[0]); ys.append(mouse.pos[1])
    assert min(xs) <= 10 and max(xs) >= 1909 and min(ys) <= 10 and max(ys) >= 1069


def test_zone_follows_the_finger_past_an_edge():
    # recorded session: the hand drifted down-left and the cursor stayed pinned in the corner
    mouse = FakeMouse()
    c = CursorController(mouse, 1920, 1080, region=(0.4, 0.4, 0.6, 0.6))
    c.recenter(make_hand())
    c.update(make_hand(dx=-0.25, dy=0.2), "cursor", 0.0)        # far past the bottom-left corner
    assert mouse.pos == (0, 1079)
    c.lift()
    c.update(make_hand(dx=-0.20, dy=0.15), "cursor", 1.0)       # coming back a little
    assert mouse.pos[0] > 400 and mouse.pos[1] < 850            # back by 1/4 of the zone = 1/4 of the screen
    fixed = CursorController(FakeMouse(), 1920, 1080, region=(0.4, 0.4, 0.6, 0.6), follow=False)
    fixed.recenter(make_hand())
    fixed.update(make_hand(dx=-0.25, dy=0.2), "cursor", 0.0)
    fixed.lift()
    fixed.update(make_hand(dx=-0.20, dy=0.15), "cursor", 1.0)
    assert fixed.mouse.pos == (0, 1079)                         # without follow: still pinned
