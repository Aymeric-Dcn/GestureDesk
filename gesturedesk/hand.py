"""Hand analysis: extended fingers, modes (cursor / scroll), held gestures and swipes.

All distances are computed in 3D (x, y in pixels + MediaPipe z at the same scale)
and normalized by the hand size, so it works whether the hand is close to or far
from the webcam, and even when the finger points towards the screen.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

# MediaPipe Hands landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

# MediaPipe canned gestures already used by the cursor: never shortcuts.
POINTER_GESTURES = {"Pointing_Up", "Victory"}


@dataclass
class HandFrame:
    """One detected hand in one frame (normalized 0..1 coordinates, mirrored image)."""
    pts: list            # 21 normalized (x, y, z) tuples
    handedness: str      # "Left" / "Right"
    gesture: str         # MediaPipe canned gesture ("Open_Palm", "None", ...)
    gesture_score: float
    w: int               # image width in pixels
    h: int

    def p3(self, i):
        x, y, z = self.pts[i]
        return (x * self.w, y * self.h, z * self.w)

    def dist(self, a, b):
        return math.dist(self.p3(a), self.p3(b))

    @property
    def scale(self):
        return max(self.dist(WRIST, MIDDLE_MCP), 1e-6)

    def extended(self, tip, pip):
        """A finger is extended if its tip is clearly farther from the wrist than its joint."""
        return self.dist(WRIST, tip) > 1.12 * self.dist(WRIST, pip)

    @property
    def fingers(self):
        return {
            "index": self.extended(INDEX_TIP, INDEX_PIP),
            "middle": self.extended(MIDDLE_TIP, MIDDLE_PIP),
            "ring": self.extended(RING_TIP, RING_PIP),
            "pinky": self.extended(PINKY_TIP, PINKY_PIP),
        }

    @property
    def pinch(self):
        """Thumb tip ↔ index tip distance (normalized). Small = pinched = click."""
        return self.dist(THUMB_TIP, INDEX_TIP) / self.scale

    @property
    def trigger(self):
        """Thumb ↔ side of the index distance (normalized). Small = trigger pressed (click: thumb)."""
        return min(self.dist(THUMB_TIP, INDEX_MCP), self.dist(THUMB_TIP, INDEX_PIP)) / self.scale

    def click_value(self, method="pinch"):
        return self.pinch if method == "pinch" else self.trigger

    @property
    def index_up(self):
        """Index pointing upwards (tip above its middle joint, itself above the knuckle)."""
        return self.pts[INDEX_TIP][1] < self.pts[INDEX_PIP][1] < self.pts[INDEX_MCP][1]

    @property
    def palm(self):
        xs = [self.pts[i][0] for i in (WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP)]
        ys = [self.pts[i][1] for i in (WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP)]
        return sum(xs) / 4, sum(ys) / 4

    PINCH_RELEASE = 0.45

    def raw_mode(self, keep=None):
        """keep="cursor" while a pinch is held: pinching bends the index, which must not
        end cursor mode in the middle of a click or a drag.
        A pinching hand is never in scroll mode: the middle finger often looks extended
        for a moment while pinching (seen in a recorded session)."""
        f = self.fingers
        if f["ring"] or f["pinky"]:
            return "none"
        if keep == "cursor":
            return "cursor"
        if f["index"] and f["middle"] and self.pinch >= self.PINCH_RELEASE:
            return "scroll"
        if f["index"]:
            return "cursor"
        return "none"


class ModeTracker:
    """Avoids mode changes caused by a single noisy frame."""

    def __init__(self, frames=3):
        self.frames = frames
        self.mode = "none"
        self._cand, self._n = "none", 0

    def update(self, raw):
        if raw == self.mode:
            self._cand, self._n = raw, 0
            return self.mode
        if raw == self._cand:
            self._n += 1
        else:
            self._cand, self._n = raw, 1
        if self._n >= self.frames:
            self.mode, self._n = raw, 0
        return self.mode


class Trigger:
    """Trigger with hysteresis: pressed < press_th, released > release_th."""

    def __init__(self, press_th=0.38, release_th=0.55):
        self.press_th, self.release_th = press_th, release_th
        self.down = False

    def update(self, value):
        if not self.down and value < self.press_th:
            self.down = True
            return "press"
        if self.down and value > self.release_th:
            self.down = False
            return "release"
        return None


@dataclass
class _Hold:
    label: str = "None"
    since: float = 0.0
    origin: tuple = (0.0, 0.0)
    fired_at: float | None = None


class GestureEngine:
    """Turns gestures into events: held gestures (with repeat) and swipes.

    actions_cfg: dict event_name -> {hold, repeat, ...}
    """

    def __init__(self, actions_cfg, min_score=0.6, swipe_dist=0.22, swipe_window=0.35,
                 cooldown=0.8, still_tol=0.08):
        self.cfg = actions_cfg
        self.min_score = min_score
        self.swipe_dist, self.swipe_window = swipe_dist, swipe_window
        self.cooldown, self.still_tol = cooldown, still_tol
        self.hold = _Hold()
        self.trail = deque()
        self.blocked_until = 0.0

    def reset(self):
        self.hold = _Hold()
        self.trail.clear()

    def update(self, hand: HandFrame | None, t: float, allow: bool = True):
        """Returns the list of events fired on this frame."""
        if hand is None or not allow:
            self.reset()
            return []
        events = []
        label = hand.gesture if hand.gesture_score >= self.min_score else "None"
        if label in POINTER_GESTURES:
            label = "None"
        px, py = hand.palm

        # --- swipes (open hand moving fast) ---
        if label == "Open_Palm" or sum(hand.fingers.values()) >= 4:
            self.trail.append((t, px, py))
            while self.trail and t - self.trail[0][0] > self.swipe_window:
                self.trail.popleft()
            if t >= self.blocked_until and len(self.trail) >= 3:
                dx = px - self.trail[0][1]
                dy = py - self.trail[0][2]
                name = None
                if abs(dx) > self.swipe_dist and abs(dx) > 2 * abs(dy):
                    name = "swipe_right" if dx > 0 else "swipe_left"
                elif abs(dy) > self.swipe_dist and abs(dy) > 2 * abs(dx):
                    name = "swipe_down" if dy > 0 else "swipe_up"
                if name:
                    events.append(name)
                    self.blocked_until = t + self.cooldown
                    self.trail.clear()
                    self.hold = _Hold(label, t, (px, py), fired_at=t)  # no "held" right after
                    return events
        else:
            self.trail.clear()

        # --- held gestures ---
        h = self.hold
        moved = math.dist((px, py), h.origin) > self.still_tol
        if label != h.label or moved:
            self.hold = h = _Hold(label, t, (px, py))
        if label == "None" or t < self.blocked_until:
            return events
        spec = self.cfg.get(label)
        if not spec:
            return events
        hold_t = float(spec.get("hold", 0.6))
        repeat = spec.get("repeat")
        if h.fired_at is None:
            if t - h.since >= hold_t:
                h.fired_at = t
                events.append(label)
        elif repeat and t - h.fired_at >= float(repeat):
            h.fired_at = t
            events.append(label)
        return events


@dataclass
class CursorController:
    """Cursor driven by the hand + pinch (thumb + index) to click / drag.

    relative=False (default): a small `region` of the webcam image is mapped to the
    whole screen; recenter() moves it to where your hand naturally is.
    relative=True: works like a touchpad. Only hand *movements* move the
    cursor, with pointer acceleration: slow = precise, fast = crosses the screen.
    Leaving cursor mode "lifts the finger", so you can reposition your hand and
    scrolling never drags the cursor anywhere.

    mouse: object with get() -> (x, y), move(x, y), press(button), release(button), scroll(ticks)
    """
    mouse: object
    screen_w: int
    screen_h: int
    relative: bool = False
    anchor: str = "tip"                      # "tip" (follows the fingertip) or "knuckle" (base of the index)
    speed: float = 2.5                       # relative: screen widths per image width at normal speed
    accel: float = 1.5                       # relative: pointer acceleration
    region: tuple = (0.39, 0.42, 0.61, 0.58) # absolute: webcam image area mapped to the screen (22 % x 16 %)
    follow: bool = True                      # absolute: a finger going past an edge drags the zone along
    drag_delay: float = 0.35                 # (thumb click only) held longer -> drag and drop
    right_hold: float = 2.5                  # pinch held still this long -> right click (0 = never)
    drag_move: float = 0.25                  # hand movement (in hand sizes) that turns a pinch into a drag
    click: str = "pinch"                     # "pinch" (thumb + index tips) or "thumb" (thumb against the index)
    scroll_gain: float = 60.0                # drag: wheel ticks per image height
    scroll_invert: bool = True               # True: hand up = page goes up (like pushing the page)
    scroll_mode: str = "rate"                # rate: joystick (offset from start = speed) | drag
    scroll_speed: float = 15.0               # rate: wheel notches per second for an offset of 10 % of the image
    scroll_deadzone: float = 0.02            # rate: offset ignored around the starting point
    press_th: float = 0.30
    release_th: float = 0.45
    filt: object = None

    pos: tuple = field(default=(0, 0), init=False)
    _fpos: tuple = field(default=(0.0, 0.0), init=False)
    _last: tuple | None = field(default=None, init=False)
    _btn: str | None = field(default=None, init=False)
    _pressed_at: float = field(default=0.0, init=False)
    _pending: tuple | None = field(default=None, init=False)   # (t, click pos, knuckle at press)
    _consumed: bool = field(default=False, init=False)          # right click done, wait for release
    _drag_off: tuple = field(default=(0.0, 0.0), init=False)
    _hist: deque = field(default_factory=lambda: deque(maxlen=8), init=False)
    _scroll_y: float | None = field(default=None, init=False)
    _scroll_t: float = field(default=0.0, init=False)
    _scroll_acc: float = field(default=0.0, init=False)

    def __post_init__(self):
        self.trigger = Trigger(self.press_th, self.release_th)

    def _map(self, x, y):
        x0, y0, x1, y1 = self.region
        u = min(max((x - x0) / (x1 - x0), 0.0), 1.0)
        v = min(max((y - y0) / (y1 - y0), 0.0), 1.0)
        return u * (self.screen_w - 1), v * (self.screen_h - 1)

    def _clamp(self, x, y):
        return min(max(x, 0.0), self.screen_w - 1.0), min(max(y, 0.0), self.screen_h - 1.0)

    def recenter(self, hand: HandFrame):
        """Absolute mode: centre the mapped region on where the hand is now (same size)."""
        i = INDEX_MCP if self.anchor == "knuckle" else INDEX_TIP
        x, y = hand.pts[i][0], hand.pts[i][1]
        x0, y0, x1, y1 = self.region
        hw, hh = (x1 - x0) / 2, (y1 - y0) / 2
        x, y = min(max(x, hw), 1 - hw), min(max(y, hh), 1 - hh)
        self.region = (round(x - hw, 3), round(y - hh, 3), round(x + hw, 3), round(y + hh, 3))
        self.lift()
        return self.region

    def end_scroll(self):
        """Hand left scroll mode: the next scroll starts from its own point."""
        self._scroll_y = None
        self._scroll_acc = 0.0

    def lift(self):
        """Hand left cursor mode: the next movement starts from the current cursor position."""
        self._last = None
        self._hist.clear()
        if self.filt:
            self.filt.reset()

    @property
    def busy(self):
        """A pinch is in progress (click pending, drag, or right click waiting for release)."""
        return bool(self._btn or self._pending or self._consumed or self.trigger.down)

    def release_all(self):
        if self._btn:
            self.mouse.release(self._btn)
            self._btn = None
        self._pending, self._consumed = None, False
        self.trigger.down = False
        self.end_scroll()
        self.lift()

    def _follow(self, x, y):
        """The hand drifts (it slowly drops when relaxed): instead of pinning the cursor
        to the edge, a finger going past an edge pushes the zone along with it, so
        moving back brings the cursor back immediately."""
        x0, y0, x1, y1 = self.region
        dx = x - x1 if x > x1 else (x - x0 if x < x0 else 0.0)
        dy = y - y1 if y > y1 else (y - y0 if y < y0 else 0.0)
        if dx or dy:
            self.region = (x0 + dx, y0 + dy, x1 + dx, y1 + dy)

    def _target(self, hand: HandFrame, t: float):
        """Where the cursor should go for this frame (float screen coordinates)."""
        i = INDEX_MCP if self.anchor == "knuckle" else INDEX_TIP
        ax, ay = hand.pts[i][0] * self.screen_w, hand.pts[i][1] * self.screen_h
        if not self.relative:
            if self.follow and not self.busy_buttons:
                self._follow(hand.pts[i][0], hand.pts[i][1])
            ax, ay = self._map(hand.pts[i][0], hand.pts[i][1])
        if self.filt:
            ax, ay = self.filt(ax, ay, t)
        if not self.relative:
            return ax, ay
        if self._last is None:  # finger "touches the pad": no jump
            self._last = (ax, ay, t)
            self._fpos = tuple(map(float, self.mouse.get()))
            return self._fpos
        lx, ly, lt = self._last
        self._last = (ax, ay, t)
        dt = max(t - lt, 1e-3)
        dx, dy = ax - lx, ay - ly
        v = math.hypot(dx / self.screen_w, dy / self.screen_h) / dt   # image widths per second
        gain = self.speed * min(max(0.4 + self.accel * v, 0.4), 3.0)
        self._fpos = self._clamp(self._fpos[0] + dx * gain, self._fpos[1] + dy * gain)
        return self._fpos

    def update(self, hand: HandFrame, mode: str, t: float, suppress_move=False):
        """mode: 'cursor' (move + pinch to click) or 'scroll' (wheel only, never clicks)."""
        if mode == "scroll":
            if self.busy:
                self.release_all()
            self.lift()  # the cursor never moves while scrolling
            self._scroll(hand, t)
            return None
        self._scroll_y = None
        if self.click == "thumb":
            return self._update_thumb(hand, t, suppress_move)

        ev = self.trigger.update(hand.click_value("pinch"))
        sx, sy = self._target(hand, t)
        self._hist.append((t, sx, sy))
        knuckle = hand.pts[INDEX_MCP]

        if ev == "press" and not self.busy_buttons:
            # pinching moves the fingertip: click where the finger was ~80 ms earlier
            p = next((h for h in reversed(self._hist) if t - h[0] >= 0.08), self._hist[0])
            self._pending = (t, (int(p[1]), int(p[2])), knuckle)
            self.pos = self._pending[1]
            self._fpos = (float(self.pos[0]), float(self.pos[1]))
            self.mouse.move(*self.pos)
        elif ev == "release":
            if self._pending:                      # short pinch: left click
                self.mouse.move(*self._pending[1])
                self.mouse.press("left")
                self.mouse.release("left")
            elif self._btn:                        # end of a drag
                self.mouse.release(self._btn)
            self._btn, self._pending, self._consumed = None, None, False
            self.lift()
            return ev

        if self._pending:
            t0, cpos, k0 = self._pending
            moved = math.hypot((knuckle[0] - k0[0]) * hand.w, (knuckle[1] - k0[1]) * hand.h) / hand.scale
            if moved > self.drag_move:             # the hand moves while pinched: drag
                self.mouse.move(*cpos)
                self.mouse.press("left")
                self._btn, self._pending = "left", None
                self._drag_off = (sx - cpos[0], sy - cpos[1])   # no jump when the drag starts
            elif self.right_hold and t - t0 >= self.right_hold:   # pinched and still: right click
                self.mouse.press("right")
                self.mouse.release("right")
                self._pending, self._consumed = None, True
            return ev
        if self._consumed:
            return ev
        if self._btn:                              # dragging
            sx, sy = self._clamp(sx - self._drag_off[0], sy - self._drag_off[1])
        if not suppress_move:
            self.pos = (int(sx), int(sy))
            self.mouse.move(*self.pos)
        return ev

    @property
    def busy_buttons(self):
        return bool(self._btn or self._pending or self._consumed)

    def _scroll(self, hand, t):
        y = (hand.pts[INDEX_MCP][1] + hand.pts[MIDDLE_MCP][1]) / 2   # knuckles: steady
        sign = -1.0 if self.scroll_invert else 1.0
        if self._scroll_y is None:
            self._scroll_y, self._scroll_t, self._scroll_acc = y, t, 0.0   # starting point
        else:
            if self.scroll_mode == "rate":
                # joystick: hand above / below the starting point = scroll speed,
                # back to the starting point = stop. No big movements, no return stroke.
                off = self._scroll_y - y
                mag = max(abs(off) - self.scroll_deadzone, 0.0)
                dt = min(max(t - self._scroll_t, 0.0), 0.1)
                self._scroll_acc += sign * math.copysign(mag, off) / 0.1 * self.scroll_speed * dt
            else:
                self._scroll_acc += sign * (self._scroll_y - y) * self.scroll_gain
                self._scroll_y = y
            ticks = int(self._scroll_acc)  # int() truncates towards 0 in both directions
            if ticks:
                self.mouse.scroll(ticks)
                self._scroll_acc -= ticks
        self._scroll_t = t

    def _update_thumb(self, hand, t, suppress_move):
        """click: thumb — the first version (thumb lowered against the index = button down)."""
        ev = self.trigger.update(hand.click_value("thumb"))
        sx, sy = self._target(hand, t)
        self._hist.append((t, sx, sy))
        frozen = self._btn and (t - self._pressed_at) < self.drag_delay
        if not frozen and not suppress_move:
            self.pos = (int(sx), int(sy))
            self.mouse.move(*self.pos)
        elif frozen and self.relative:
            self._fpos = tuple(map(float, self.pos))
        if ev == "press" and not self._btn:
            if len(self._hist) >= 3:
                target = next((p for p in reversed(self._hist) if t - p[0] >= 0.08), self._hist[0])
                self.pos = (int(target[1]), int(target[2]))
                self._fpos = (float(target[1]), float(target[2]))
                self.mouse.move(*self.pos)
            self.mouse.press("left")
            self._btn, self._pressed_at = "left", t
        elif ev == "release" and self._btn:
            self.mouse.release(self._btn)
            self._btn = None
        return ev
