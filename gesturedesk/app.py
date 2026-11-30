"""Main loop: webcam -> hands + face -> cursor, shortcuts, automatic audio switching."""
from __future__ import annotations

import math
import sys
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from .actions import ActionRunner, Mouse, lock_workstation
from .audio import AudioSwitcher, decide
from .filters import OneEuro2D
from .hand import (HAND_CONNECTIONS, INDEX_TIP, CursorController, GestureEngine, HandFrame,
                   ModeTracker)
from .models import ROOT
from .system import IS_WIN, foreground_exe, make_dpi_aware, screen_size
from .wearables import (CLASSIFIERS, KP_MOUTH, Embedder, Presence, StableState, face_geometry,
                        head_crops)

SAMPLES_PATH = ROOT / "data" / "wear_samples.npz"
WIN_NAME = "GestureDesk"


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def beep(high=True):
    if IS_WIN:
        import winsound
        winsound.Beep(1200 if high else 500, 70)


def open_camera(cfg):
    c = cfg["camera"]
    cap = cv2.VideoCapture(c["index"], cv2.CAP_DSHOW if IS_WIN else cv2.CAP_ANY)
    if not cap.isOpened():
        sys.exit(f"Cannot open webcam {c['index']} (try camera.index: 1)")
    # Without MJPG, most USB webcams send raw frames and drop to ~10 fps in 720p.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, c["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c["height"])
    cap.set(cv2.CAP_PROP_FPS, c["fps"])
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    log(f"[camera] {w}x{h} @ {cap.get(cv2.CAP_PROP_FPS):.0f} fps requested "
        "(the real rate is the fps shown in the preview)")
    return cap


def make_face_detector(path):
    return vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=str(path)),
        running_mode=vision.RunningMode.VIDEO, min_detection_confidence=0.5))


def best_face(result, scale=1.0):
    """Biggest face. scale: factor from the processed (downscaled) image to the full frame,
    because the face box is in pixels of the image it was detected on."""
    if not result or not result.detections:
        return None
    d = max(result.detections, key=lambda d: d.bounding_box.width * d.bounding_box.height)
    if scale == 1.0:
        return d
    from types import SimpleNamespace as NS
    bb = d.bounding_box
    return NS(bounding_box=NS(origin_x=bb.origin_x * scale, origin_y=bb.origin_y * scale,
                              width=bb.width * scale, height=bb.height * scale),
              keypoints=d.keypoints, categories=getattr(d, "categories", None))


class Clock:
    """Strictly increasing timestamps in ms, required by MediaPipe's VIDEO mode."""

    def __init__(self):
        self.t0, self.last = time.monotonic(), -1

    def ms(self):
        ts = int((time.monotonic() - self.t0) * 1000)
        self.last = ts if ts > self.last else self.last + 1
        return self.last


class App:
    def __init__(self, cfg, paths):
        self.cfg = cfg
        make_dpi_aware()
        self.sw, self.sh = screen_size()
        self.armed = True
        self.gestures_on = bool(cfg["gestures"].get("enabled", False))
        self.preview = bool(cfg.get("preview", True))
        self.quit = False

        self.rec = vision.GestureRecognizer.create_from_options(vision.GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=str(paths["gesture"])),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.5))
        self.face = make_face_detector(paths["face"])

        cc = cfg["cursor"]
        self.cursor = CursorController(
            mouse=Mouse(), screen_w=self.sw, screen_h=self.sh,
            relative=cc.get("mode", "absolute") == "relative", anchor=cc.get("anchor", "knuckle"),
            speed=cc.get("speed", 2.5), accel=cc.get("accel", 1.5), region=tuple(cc["region"]),
            drag_delay=cc["drag_delay"], scroll_gain=cc["scroll_gain"], click=cc.get("click", "pinch"),
            right_hold=cc.get("right_hold", 2.5), drag_move=cc.get("drag_move", 0.25),
            follow=cc.get("follow", True),
            scroll_invert=cc.get("scroll_invert", True), scroll_mode=cc.get("scroll_mode", "rate"),
            scroll_speed=cc.get("scroll_speed", 15.0), scroll_deadzone=cc.get("scroll_deadzone", 0.02),
            press_th=cc["trigger"]["press"], release_th=cc["trigger"]["release"],
            filt=OneEuro2D(**cc["smoothing"]))
        self.modes = ModeTracker()
        g = cfg["gestures"]
        self.base_actions = dict(cfg["actions"])
        self.actions = dict(self.base_actions)
        self.engine = GestureEngine(self.actions, min_score=cfg["hand"]["min_score"],
                                    swipe_dist=g["swipe_dist"], cooldown=g["cooldown"])
        self.runner = ActionRunner(builtins={
            "toggle_armed": self.toggle_armed,
            "toggle_preview": self.toggle_preview,
            "toggle_gestures": self.toggle_gestures,
            "lock": lock_workstation,
        }, log=log)

        # foreground app profiles
        self.apps = {k.lower(): v for k, v in (cfg.get("apps") or {}).items()}
        self.fg, self.fg_checked, self.app_disabled = None, 0.0, False

        # automatic audio switching
        a = cfg["audio"]
        self.audio_on = a["enabled"]
        self.audio = None
        if self.audio_on:
            if IS_WIN:
                from . import audio_win
                self.audio = AudioSwitcher(audio_win, a, log=log, on_fail=self._audio_failed)
            else:
                log("[audio] audio switching is only available on Windows")
            self.embedder = Embedder(paths["embedder"])
            self.knn = CLASSIFIERS[a.get("classifier", "linear")].load(SAMPLES_PATH)
            if self.knn.stale:
                log("[audio] calibration made with an older version -> run `python -m gesturedesk calibrate` again")
            elif not self.knn.ready:
                log("[audio] not calibrated yet -> run `python -m gesturedesk calibrate`")
            self.wear = StableState(a["confirm"], min_conf=0.0)  # thresholds are applied by decide()
            self.wear_pred, self.wear_checked = (None, 0.0), 0.0
            self.bt_blocked = {}  # label -> monotonic time until which it is ignored
            self.audio_watched = 0.0

        p = cfg["presence"]
        self.presence = Presence(p["away_after"]) if p["enabled"] else None
        self.shh_since, self.shh_fired = None, False
        self.fps = 0.0
        self.perf_cam = self.perf_proc = 0.0
        self.perf_logged = 0.0
        self.last_hand = None
        self.recorder = None
        if cfg.get("record"):
            from .replay import Recorder
            self.recorder = Recorder(cfg["record"])
            log(f"[record] recording the session to {cfg['record']}")
        self.recenter_pending = bool(cc.get("recenter_on_start", True)) and not self.cursor.relative

    # ---------- built-in actions ----------
    def toggle_gestures(self, on=None):
        """Hand gestures and cursor on / off (off by default: they weren't reliable enough)."""
        self.gestures_on = (not self.gestures_on) if on is None else bool(on)
        self.cursor.release_all()
        log(f"Hand gestures {'ON' if self.gestures_on else 'OFF'}")

    def toggle_armed(self):
        self.armed = not self.armed
        self.cursor.release_all()
        beep(self.armed)
        log(f"Control {'ENABLED' if self.armed else 'PAUSED'}")

    def toggle_preview(self):
        self.preview = not self.preview

    def recenter(self):
        """Hotkey: the cursor zone is centred on where the hand is (or will be next)."""
        self.recenter_pending = True

    def start_voice(self):
        """Voice assistant in the background (Whisper loads in a few seconds)."""
        vcfg = self.cfg.get("voice") or {}
        if not vcfg.get("enabled"):
            return

        def boot():
            try:
                from .voice.run import start_voice
                switcher = self.audio
                if switcher is None and IS_WIN:
                    from . import audio_win
                    switcher = AudioSwitcher(audio_win, self.cfg["audio"], log=log)
                start_voice(vcfg, log=log, runner=self.runner, switcher=switcher,
                            hooks={"gestures": self.toggle_gestures, "lock": lock_workstation})
            except ImportError as e:
                log(f"[voice] not available ({e.name} missing): pip install -r requirements.txt")
            except Exception as e:
                log(f"[voice] could not start: {e}")

        import threading
        threading.Thread(target=boot, daemon=True, name="voice-boot").start()

    def start_hotkeys(self):
        from pynput import keyboard
        hk = self.cfg["hotkeys"]
        self._hk = keyboard.GlobalHotKeys({
            hk["toggle_armed"]: self.toggle_armed,
            hk["toggle_preview"]: self.toggle_preview,
            hk.get("toggle_gestures", "<ctrl>+<alt>+h"): self.toggle_gestures,
            hk.get("recenter", "<ctrl>+<alt>+c"): self.recenter,
            hk["quit"]: lambda: setattr(self, "quit", True),
        })
        self._hk.start()

    # ---------- steps ----------
    def pick_hand(self, res, w, h):
        prefer = self.cfg["hand"]["prefer"]
        hands = []
        for i, lms in enumerate(res.hand_landmarks):
            side = res.handedness[i][0].category_name if res.handedness else "?"
            g = res.gestures[i][0] if res.gestures and res.gestures[i] else None
            hands.append(HandFrame([(l.x, l.y, l.z) for l in lms], side,
                                   g.category_name if g else "None", g.score if g else 0.0, w, h))
        if not hands:
            return None
        if prefer != "any":
            for hf in hands:
                if hf.handedness == prefer:
                    return hf
        return hands[0]

    def check_foreground(self, t):
        if t - self.fg_checked < 1.0:
            return
        self.fg_checked = t
        exe = foreground_exe()
        if exe == self.fg:
            return
        self.fg = exe
        prof = self.apps.get((exe or "").lower(), {})
        self.app_disabled = bool(prof.get("disable"))
        self.actions = {**self.base_actions, **(prof.get("actions") or {})}
        self.engine.cfg = self.actions
        if self.app_disabled:
            self.cursor.release_all()
            log(f"[app] {exe}: gestures disabled")

    def check_audio(self, rgb, face, t):
        if not self.audio_on or t - self.wear_checked < self.cfg["audio"]["check_every"]:
            return
        self.wear_checked = t
        if face is None or not self.knn.ready:
            return
        box, kps = face_geometry(face, rgb.shape[1], rgb.shape[0])
        feat = self.embedder.features(head_crops(rgb, box, kps))
        if feat is None:
            return
        blocked = {l for l, until in self.bt_blocked.items() if until > t}
        a = self.cfg["audio"]
        label, conf = decide(self.knn.scores(feat), a["profiles"], a["min_conf"], blocked)
        self.wear_pred = (label, conf)
        if self.audio and a.get("sticky_bluetooth", True) and self.audio.holds(label):
            return  # AirPods still connected: the camera's "nothing" is ignored
        changed = self.wear.update(label, conf, t)
        if changed:
            log(f"[audio] detected: {changed} ({conf:.0%})")
            if self.audio:
                self.audio.switch(changed)  # background thread (Bluetooth connection can take seconds)

    def _audio_failed(self, label):
        """Called by the audio thread when e.g. the AirPods did not connect (still in their case)."""
        retry = float(self.cfg["audio"].get("retry_after", 30))
        self.bt_blocked[label] = time.monotonic() + retry
        self.wear.state = None  # re-apply whatever is detected next
        log(f"[audio] ignoring '{label}' for {retry:.0f} s")

    @staticmethod
    def over_face(hand, face):
        """Hand in front of the face: landmarks get unstable, the cursor must not move."""
        if hand is None or face is None:
            return False
        box, _ = face_geometry(face, hand.w, hand.h)
        x, y, bw, bh = box
        m = 0.15
        for i in (INDEX_TIP, 5):  # tip and knuckle of the index
            px, py = hand.pts[i][0] * hand.w, hand.pts[i][1] * hand.h
            if x - m * bw <= px <= x + (1 + m) * bw and y - m * bh <= py <= y + (1 + m) * bh:
                return True
        return False

    def near_mouth(self, hand, face):
        if hand is None or face is None:
            return False
        box, kps = face_geometry(face, hand.w, hand.h)
        tx, ty = hand.pts[INDEX_TIP][0] * hand.w, hand.pts[INDEX_TIP][1] * hand.h
        return math.dist((tx, ty), kps[KP_MOUTH]) < 0.25 * box[2]

    def handle_shh(self, hand, face, t, active):
        spec = self.actions.get("shh")
        if not (active and spec and hand and hand.raw_mode() == "cursor" and hand.index_up
                and self.near_mouth(hand, face)):
            self.shh_since, self.shh_fired = None, False
            return False
        if self.shh_since is None:
            self.shh_since = t
        if not self.shh_fired and t - self.shh_since >= float(spec.get("hold", 0.5)):
            self.shh_fired = True
            self.runner.run("shh", spec)
        return True

    # ---------- loop ----------
    def run(self):
        cap = open_camera(self.cfg)
        self.start_hotkeys()
        self.start_voice()
        clock = Clock()
        face, n, t_prev, win_open, mode = None, 0, time.monotonic(), False, "none"
        hk = self.cfg["hotkeys"]
        log(f"GestureDesk started — screen {self.sw}x{self.sh}. "
            f"{hk['toggle_armed']} = pause, {hk['toggle_preview']} = preview, "
            f"{hk.get('recenter', '<ctrl>+<alt>+c')} = recentre the cursor zone, {hk['quit']} = quit")
        try:
            while not self.quit:
                r0 = time.perf_counter()
                ok, frame = cap.read()
                r1 = time.perf_counter()
                if not ok:
                    time.sleep(0.05)
                    continue
                frame = cv2.flip(frame, 1)          # mirror: move right = cursor goes right
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                # Detection runs on a smaller copy (landmarks are normalized, so nothing
                # changes for the cursor); the full frame is kept for the ear crops.
                pw = int(self.cfg["camera"].get("process_width", 640))
                small = cv2.resize(rgb, (pw, round(h * pw / w)), interpolation=cv2.INTER_AREA) if w > pw else rgb
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=small)
                ts, t = clock.ms(), time.monotonic()

                # gestures off: no hand detection at all (saves CPU), only the face for audio
                hand = self.pick_hand(self.rec.recognize_for_video(img, ts), w, h) if self.gestures_on else None
                if n % 3 == 0:
                    face = best_face(self.face.detect_for_video(img, ts), scale=w / small.shape[1])
                n += 1

                self.check_foreground(t)
                self.check_audio(rgb, face, t)
                if self.audio_on and self.audio and t - self.audio_watched > 2.0:
                    self.audio_watched = t
                    gone = self.audio.watch()
                    if gone:
                        self.wear.state = gone
                if self.presence:
                    ev = self.presence.update(face is not None, t)
                    if ev == "away":
                        self.runner.run("away", self.cfg["presence"]["on_away"])

                active = self.armed and not self.app_disabled
                keep = "cursor" if self.cursor.busy and mode == "cursor" else None
                mode = self.modes.update(hand.raw_mode(keep=keep) if hand else "none")
                shh = self.handle_shh(hand, face, t, active)

                on_face = self.over_face(hand, face)
                if active and hand and mode in ("cursor", "scroll") and self.recenter_pending:
                    region = self.cursor.recenter(hand)
                    self.recenter_pending = False
                    log(f"[cursor] zone centred on your hand: region: {list(region)}")
                if active and hand and mode in ("cursor", "scroll") and on_face and not self.cursor.busy:
                    self.cursor.lift()  # frozen while the hand is in front of the face
                    self.cursor.end_scroll()
                    self.engine.reset()
                elif active and hand and mode in ("cursor", "scroll") and self.cfg["cursor"]["enabled"]:
                    self.cursor.update(hand, mode, t, suppress_move=shh)
                    self.engine.reset()
                else:
                    if self.cursor.busy:
                        self.cursor.release_all()
                    self.cursor.lift()
                    self.cursor.end_scroll()
                    events = self.engine.update(hand, t, allow=not self.app_disabled)
                    for e in events:
                        spec = self.actions.get(e)
                        if not spec:
                            continue
                        if self.armed or spec.get("builtin") == "toggle_armed":
                            self.runner.run(e, spec)

                if self.recorder:
                    fb = face_geometry(face, w, h)[0] if face is not None else None
                    self.recorder.write(t, mode, hand, self.cursor.pos, fb, w, h)

                dt = t - t_prev
                t_prev = t
                self.fps = 0.9 * self.fps + 0.1 * (1 / dt if dt > 0 else 0)
                # where the time goes: waiting for the camera, or our own processing
                self.perf_cam = 0.9 * self.perf_cam + 0.1 * (r1 - r0) * 1000
                self.perf_proc = 0.9 * self.perf_proc + 0.1 * (time.perf_counter() - r1) * 1000
                if t - self.perf_logged > 10:
                    self.perf_logged = t
                    log(f"[perf] {self.fps:.0f} fps — camera wait {self.perf_cam:.0f} ms, "
                        f"processing {self.perf_proc:.0f} ms per frame")
                if self.preview:
                    self.draw_hud(frame, hand, face, mode)
                    cv2.imshow(WIN_NAME, frame)
                    win_open = True
                    k = cv2.waitKey(1) & 0xFF
                    if k in (27, ord("q")):
                        break
                    if cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        self.preview = False
                elif win_open:
                    try:
                        cv2.destroyWindow(WIN_NAME)
                    except cv2.error:
                        pass
                    win_open = False
        finally:
            self.cursor.release_all()
            if self.recorder:
                self.recorder.close()
                log(f"[record] saved {self.cfg['record']}")
            cap.release()
            cv2.destroyAllWindows()

    # ---------- HUD ----------
    def draw_hud(self, frame, hand, face, mode):
        h, w = frame.shape[:2]
        if not self.cursor.relative:
            x0, y0, x1, y1 = self.cfg["cursor"]["region"]
            cv2.rectangle(frame, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (90, 90, 90), 1)
        if face is not None:
            box, kps = face_geometry(face, w, h)
            bx, by, bw, bh = map(int, box)
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (200, 160, 0), 1)
            for i in (4, 5):
                cv2.circle(frame, tuple(map(int, kps[i])), 4, (200, 160, 0), -1)
        if hand:
            pts = [(int(x * w), int(y * h)) for x, y, _ in hand.pts]
            col = {"cursor": (0, 220, 255), "scroll": (255, 120, 0)}.get(mode, (0, 255, 0))
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], col, 2)
            cv2.circle(frame, pts[INDEX_TIP], 7, (0, 0, 255) if self.cursor.trigger.down else col, -1)
            tv = hand.click_value(self.cursor.click)
            cc = self.cfg["cursor"]["trigger"]
            # click gauge (pinch distance): helps tuning press/release
            bar = int(min(tv, 1.0) * 150)
            cv2.rectangle(frame, (10, h - 30), (160, h - 18), (60, 60, 60), -1)
            cv2.rectangle(frame, (10, h - 30), (10 + bar, h - 18),
                          (0, 0, 255) if self.cursor.trigger.down else (0, 200, 0), -1)
            for th in (cc["press"], cc["release"]):
                cv2.line(frame, (10 + int(th * 150), h - 34), (10 + int(th * 150), h - 14), (255, 255, 255), 1)
            cv2.putText(frame, f"{self.cursor.click} {tv:.2f}", (170, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            gname = f"{hand.gesture} {hand.gesture_score:.0%}"
        else:
            gname = "-"
        state = "ACTIVE" if self.armed else "PAUSED"
        if self.app_disabled:
            state = f"DISABLED ({self.fg})"
        lines = [f"{state}   mode: {mode}   gesture: {gname}",
                 f"{self.fps:4.1f} fps (camera {self.perf_cam:.0f} ms, processing {self.perf_proc:.0f} ms)"
                 f"   app: {self.fg or '-'}"]
        if self.audio_on:
            lab, conf = self.wear_pred
            lines.append(f"audio: {self.wear.state or '?'}   (seen: {lab or '-'} {conf:.0%})")
        for i, s in enumerate(lines):
            cv2.putText(frame, s, (10, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(frame, s, (10, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


# ---------------- headset / AirPods calibration ----------------
def evaluate(clf, labels):
    """Cross-validated accuracy + confusion table, as text."""
    acc, conf = clf.cross_validate()
    present = [l for l in labels if clf.counts().get(l)]
    w = max(len(l) for l in present) + 2
    lines = [f"\nEstimated accuracy: {acc:.0%}  (5-fold cross-validation, rows = truth, columns = seen as)",
             " " * w + "".join(f"{l:>{w}}" for l in present)]
    for t in present:
        lines.append(f"{t:<{w}}" + "".join(f"{conf.get((t, p), 0):>{w}}" for p in present))
    return "\n".join(lines)


def calibrate(cfg, paths):
    labels = list(cfg["audio"]["profiles"].keys())
    face_det = make_face_detector(paths["face"])
    emb = Embedder(paths["embedder"])
    clf = CLASSIFIERS[cfg["audio"].get("classifier", "linear")]
    knn = clf.load(SAMPLES_PATH)
    if knn.stale:
        print("Samples recorded with an older version were ignored: record every state again.")
    cap = open_camera(cfg)
    clock = Clock()
    rec, last, live = None, 0.0, {}
    print("\nCalibration: for each state, press its key to start / stop recording.")
    print("Move your head (left, right, up, down), change position and lighting a bit.")
    print("Tip: also record the headset around your neck / on the desk as 'none'.")
    print("Aim for ~60 samples per state. Keys: " +
          ", ".join(f"{i + 1}={l}" for i, l in enumerate(labels)) +
          ", e=evaluate accuracy, s=save, r=clear all, q=quit\n")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            face = best_face(face_det.detect_for_video(img, clock.ms()))
            t = time.monotonic()
            if face is not None:
                box, kps = face_geometry(face, rgb.shape[1], rgb.shape[0])
                crops = head_crops(rgb, box, kps)
                bx, by, bw, bh = map(int, box)
                cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (200, 160, 0), 1)
                for i in (4, 5):
                    cv2.circle(frame, tuple(map(int, kps[i])), 4, (200, 160, 0), -1)
                if rec is not None and t - last > 0.25:
                    feat = emb.features(crops)
                    if feat is not None:
                        knn.add(feat, rec)
                        last = t
                elif knn.ready and t - last > 0.4:
                    feat = emb.features(crops)
                    if feat is not None:
                        live = knn.scores(feat)
                        last = t
            if knn.ready and live:
                # live score of every state: shows which ones get confused
                txt = "I see: " + "  ".join(f"{l} {live.get(l, 0):.0%}" for l in labels)
                cv2.putText(frame, txt, (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
                cv2.putText(frame, txt, (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            counts = knn.counts()
            for i, l in enumerate(labels):
                col = (0, 0, 255) if rec == l else (255, 255, 255)
                cv2.putText(frame, f"{i + 1}  {l}: {counts.get(l, 0)}{'  [REC]' if rec == l else ''}",
                            (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            cv2.imshow("GestureDesk - calibration", frame)
            k = cv2.waitKey(1) & 0xFF
            if ord("1") <= k < ord("1") + len(labels):
                l = labels[k - ord("1")]
                rec = None if rec == l else l
            elif k == ord("s"):
                knn.save(SAMPLES_PATH)
                print(f"Saved: {dict(knn.counts())} -> {SAMPLES_PATH}")
            elif k == ord("r"):
                knn = clf()
                rec = None
            elif k == ord("e") and knn.ready:
                report = evaluate(knn, labels)
                print(report)
            elif k in (ord("q"), 27):
                knn.save(SAMPLES_PATH)
                print(f"Saved: {dict(knn.counts())}")
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
