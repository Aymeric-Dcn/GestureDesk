"""Recording / replay round trip with synthetic hands."""
from gesturedesk.replay import Recorder, load, summarize
from test_logic import make_hand


def test_record_and_replay(tmp_path):
    p = tmp_path / "s.csv"
    rec = Recorder(p)
    t = 0.0
    for i in range(60):                                   # 2 s pointing and moving right
        rec.write(t, "cursor", make_hand(dx=0.002 * i), (100 + i, 200), (250, 100, 140, 160), 1280, 720)
        t += 0.033
    for i in range(30):                                   # 1 s with no hand
        rec.write(t, "none", None, (160, 200), None, 1280, 720)
        t += 0.033
    for i in range(30):                                   # 1 s scrolling, hand held above the start
        rec.write(t, "scroll", make_hand(middle=True, dy=-0.06 if i > 3 else 0.0), (160, 200), None, 1280, 720)
        t += 0.033
    rec.close()

    frames = load(p)
    assert len(frames) == 120
    assert all(abs(a - b) < 1e-4 for a, b in zip(frames[0][1].pts[8], make_hand().pts[8]))
    assert frames[60][1] is None
    assert frames[0][3] == (250.0, 100.0, 140.0, 160.0) and frames[61][3] is None

    stats = summarize(frames, {"smoothing": {"min_cutoff": 1.2, "beta": 0.015}})
    assert 29 <= stats["fps"] <= 31
    assert stats["hand_seen_%"] == 75
    assert stats["cursor_travel_px"] > 0
    assert stats["scroll_ticks"] < 0                      # inverted: hand up = scroll down
    assert stats["clicks"] == 0
