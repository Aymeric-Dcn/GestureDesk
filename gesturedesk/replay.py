"""Session recording and replay, to tune the cursor on real data instead of guessing.

    python -m gesturedesk --record session.csv     # use it normally for ~30 s, then quit
    python -m gesturedesk replay session.csv       # stats with the current config

The CSV holds, per frame: time, detected mode, gesture, face box, the 21 hand
landmarks and the cursor position. Replaying feeds the recorded hands to a
CursorController with a fake mouse, so any setting can be tried offline.
"""
from __future__ import annotations

import csv
import math
from statistics import median

from .hand import CursorController, HandFrame, ModeTracker

HEADER = (["t", "mode", "gesture", "score", "handedness", "w", "h", "cursor_x", "cursor_y",
           "face_x", "face_y", "face_w", "face_h"]
          + [f"l{i}{a}" for i in range(21) for a in "xyz"])


class Recorder:
    def __init__(self, path):
        self.f = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        self.w.writerow(HEADER)

    def write(self, t, mode, hand: HandFrame | None, cursor_pos, face_box, w, h):
        row = [f"{t:.4f}", mode, hand.gesture if hand else "", f"{hand.gesture_score:.3f}" if hand else "",
               hand.handedness if hand else "", w, h, cursor_pos[0], cursor_pos[1]]
        row += [f"{v:.1f}" for v in face_box] if face_box else ["", "", "", ""]
        row += [f"{v:.5f}" for p in hand.pts for v in p] if hand else [""] * 63
        self.w.writerow(row)

    def close(self):
        self.f.close()


def load(path):
    """[(t, HandFrame | None, recorded_mode, face_box | None)]"""
    frames = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            hand = None
            if r["l0x"]:
                pts = [(float(r[f"l{i}x"]), float(r[f"l{i}y"]), float(r[f"l{i}z"])) for i in range(21)]
                hand = HandFrame(pts, r["handedness"], r["gesture"] or "None", float(r["score"] or 0),
                                 int(r["w"]), int(r["h"]))
            face = tuple(float(r[k]) for k in ("face_x", "face_y", "face_w", "face_h")) if r["face_x"] else None
            frames.append((float(r["t"]), hand, r["mode"], face))
    return frames


class _Mouse:
    def __init__(self, w, h):
        self.pos, self.moves, self.clicks, self.ticks = (w // 2, h // 2), [], 0, 0

    def get(self):
        return self.pos

    def move(self, x, y):
        self.pos = (x, y)
        self.moves.append((x, y))

    def press(self, b):
        self.clicks += 1

    def release(self, b):
        pass

    def scroll(self, n):
        self.ticks += n


def summarize(frames, cursor_kwargs: dict, screen=(1920, 1080)) -> dict:
    """Replays the frames through a CursorController and returns a few numbers."""
    from .filters import OneEuro2D
    smoothing = cursor_kwargs.pop("smoothing", None)
    mouse = _Mouse(*screen)
    c = CursorController(mouse, *screen, filt=OneEuro2D(**smoothing) if smoothing else None, **cursor_kwargs)
    modes = ModeTracker()
    mode, switches, prev = "none", 0, None
    recenter = not c.relative            # like the app (recenter_on_start)
    dts = [b[0] - a[0] for a, b in zip(frames, frames[1:]) if b[0] > a[0]]
    still_jitter = []
    cursor_frames = at_edge = 0
    for t, hand, _, _ in frames:
        keep = "cursor" if c.busy and mode == "cursor" else None
        new = modes.update(hand.raw_mode(keep=keep) if hand else "none")
        switches += new != mode
        mode = new
        if hand and mode in ("cursor", "scroll"):
            if recenter:
                c.recenter(hand)
                recenter = False
            before = mouse.pos
            c.update(hand, mode, t)
            if mode == "cursor":
                cursor_frames += 1
                x, y = mouse.pos
                at_edge += x <= 0 or y <= 0 or x >= screen[0] - 1 or y >= screen[1] - 1
            # cursor movement while the knuckle barely moved = jitter
            if prev is not None and mode == "cursor":
                k, kp = hand.pts[5], prev.pts[5]
                if math.hypot((k[0] - kp[0]) * hand.w, (k[1] - kp[1]) * hand.h) < 1.5:
                    still_jitter.append(math.dist(before, mouse.pos))
        else:
            if c.busy:
                c.release_all()
            c.lift()
            c.end_scroll()
        prev = hand
    duration = frames[-1][0] - frames[0][0] if len(frames) > 1 else 0
    return {
        "frames": len(frames),
        "duration_s": round(duration, 1),
        "fps": round(1 / median(dts), 1) if dts else 0,
        "hand_seen_%": round(100 * sum(1 for f in frames if f[1]) / max(len(frames), 1)),
        "mode_switches_per_s": round(switches / duration, 2) if duration else 0,
        "jitter_px_when_still": round(median(still_jitter), 1) if still_jitter else None,
        "cursor_at_edge_%": round(100 * at_edge / cursor_frames) if cursor_frames else 0,
        "cursor_travel_px": round(sum(math.dist(a, b) for a, b in zip(mouse.moves, mouse.moves[1:]))),
        "clicks": mouse.clicks,
        "scroll_ticks": mouse.ticks,
    }


def cursor_kwargs_from_config(cc: dict) -> dict:
    return dict(relative=cc.get("mode", "absolute") == "relative", anchor=cc.get("anchor", "knuckle"),
                speed=cc.get("speed", 2.5), accel=cc.get("accel", 1.5), region=tuple(cc["region"]),
                drag_delay=cc["drag_delay"], click=cc.get("click", "pinch"),
                right_hold=cc.get("right_hold", 2.5), follow=cc.get("follow", True),
                press_th=cc["trigger"]["press"], release_th=cc["trigger"]["release"],
                scroll_gain=cc["scroll_gain"], scroll_invert=cc.get("scroll_invert", True),
                scroll_mode=cc.get("scroll_mode", "rate"), scroll_speed=cc.get("scroll_speed", 15.0),
                scroll_deadzone=cc.get("scroll_deadzone", 0.02), smoothing=dict(cc["smoothing"]))
