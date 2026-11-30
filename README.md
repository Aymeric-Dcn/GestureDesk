# GestureDesk 🖐️🎧

Control your Windows PC with your webcam: cursor at your fingertip, gestures → shortcuts, and an
audio output that switches by itself when you put on your headset or your AirPods.

100 % local (MediaPipe on the CPU), no image ever leaves the PC.

## Features

| Gesture | Effect (configurable in `config.yaml`) |
|---|---|
| ☝️ **Finger gun** (index extended, thumb up) | the cursor follows the index tip |
| ↳ lower the thumb against the index | **left click** (held > 0.35 s = drag and drop) |
| ✌️ index + middle extended, move the hand up / down | **scroll wheel** |
| ↳ lower the thumb | **right click** |
| ✋ open hand held | play / pause |
| ✋ swipe → / ← | next / previous track |
| ✋ swipe ↑ / ↓ | `Win+Tab` / `Win+D` (desktop) |
| 👍 / 👎 held | volume + / − (repeats while held) |
| ✊ fist held | screenshot (`Win+Shift+S`) |
| 🤫 index on the lips | mute |
| 🤟 held 1 s | **enables / pauses all control** |

Also:
- **Automatic audio**: headset on → output (and mic) on the headset; AirPods → **connects them over
  Bluetooth** and plays on them (and releases them when you take them off); nothing → speakers.
- **Per-app profiles**: gestures automatically disabled in Assetto Corsa / ACC (automatic audio keeps
  working), different actions in VLC, etc.
- **Auto-lock** (optional) when you leave your desk.
- Global hotkeys: `Ctrl+Alt+G` pause, `Ctrl+Alt+P` webcam preview, `Ctrl+Alt+Q` quit.

## Installation

Python 3.10–3.12 recommended (MediaPipe follows Python releases with some delay).

```bat
cd GestureDesk
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The MediaPipe models (~15 MB) are downloaded automatically into `models/` on first launch.

## Getting started

1. **List your audio devices** and copy part of their name into `config.yaml → audio.profiles`:
   ```bat
   python -m gesturedesk devices
   ```
   Paired Bluetooth devices that are not connected (AirPods) are listed separately as "disconnected":
   they can still be used, GestureDesk connects them itself (`bluetooth: true` in the profile).
   Check that it works on its own with:
   ```bat
   python -m gesturedesk bt connect AirPods
   python -m gesturedesk bt disconnect AirPods
   ```
   AirPods often show up twice (stereo "Headphones" and "Headset … Hands-Free"): the `exclude`
   list skips the hands-free one, which sounds terrible. Profile names must be specific enough:
   the first match wins.

2. **Calibrate headset / AirPods / nothing** (≈ 2 min):
   ```bat
   python -m gesturedesk calibrate
   ```
   Press `1`, `2`, `3` to record each state; turn your head, move closer, lean back, switch a lamp
   on / off. Aim for ~60 samples per state, then `q`. At the bottom, "I see: …" shows live whether it
   is recognized. AirPods are small: record samples **with both ears visible**, and add more if it
   hesitates (new samples are added to the existing ones).

   Calibration only records samples, it never switches the audio: that happens when GestureDesk runs.

   AirPods vs nothing is the hard case. That's why the AirPods profile has its own low `min_conf`:
   a doubt is enough to try to connect them. If they're closed in their case they won't connect,
   GestureDesk then ignores them for `retry_after` seconds and applies the next best state.

3. **Run**:
   ```bat
   python -m gesturedesk
   ```
   or double-click `start.bat`. `pythonw -m gesturedesk` runs it without a console (set `preview: false`).

## Tuning

- **Jittery cursor** → lower `cursor.smoothing.min_cutoff` (0.6). **Laggy cursor** → raise `beta`.
- **You have to move your hand too much** → shrink `cursor.region` (the grey box in the preview).
- **Ghost clicks / missed clicks** → watch the "trigger" gauge at the bottom of the preview: set
  `trigger.press` slightly above the value with your thumb down, and `release` below the value with
  your thumb up.
- **Audio switching too slow / too jumpy** → `audio.confirm` (seconds of stability before switching).
- Start with Windows: put a shortcut to `start.bat` in `shell:startup`.

## How it works

```
webcam ─► MediaPipe GestureRecognizer ─► 21 hand landmarks + gesture
   │            └► hand.py: extended fingers (3D distances) → cursor / scroll / gesture mode
   │                 ├► CursorController: index → screen, One Euro filter, trigger with hysteresis
   │                 └► GestureEngine:    held gestures, repeats, swipes → actions.py
   └─► MediaPipe FaceDetector ─► face + ears
                └► wearables.py: 3 crops (head, left ear, right ear) → MobileNet → k-NN
                     → stable for 2.5 s → audio.py (background thread)
                          ├► audio_win.py: Bluetooth connect if needed (KSPROPSETID_BtAudio)
                          └► audio_win.py: default output / mic (IPolicyConfig)
```

Some design choices:
- **Thumb trigger rather than pinch**: when you pinch thumb and index, the index tip moves and the
  click lands next to the target. Here the index barely moves, the cursor is frozen during the click
  and goes back to where it was 80 ms earlier.
- **3D distances**: when you point at the screen (so at the webcam), the finger looks very short in
  2D; with MediaPipe's `z` depth it is still seen as extended.
- **Headset detection learned on you**: no public model recognizes "AirPods in an ear", but a k-NN on
  MobileNet embeddings of your own ears works well with a few dozen samples.

## Tests

```bat
pip install pytest
python -m pytest tests
```

`tests/test_logic.py` covers the gesture logic; `tests/test_audio.py` the audio switching (with a fake
Windows backend); `tests/test_smoke.py` runs the whole main loop with a fake webcam, fake models and
simulated time.

## Known limitations

- Windows only for audio switching and locking (the rest is cross-platform).
- Cursor on the primary screen only.
- Needs decent lighting; with backlight, hand detection drops a lot.
- AirPods are only seen if the ear is visible (long hair, hood… → add samples).
- If the AirPods are currently connected to your phone, Windows may fail to take them over; take
  them out of the case again or pause the phone's audio.
