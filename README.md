# GestureDesk 🎙️🎧🖐️

Control your Windows PC with your voice ("Jarvis, ...") and your webcam: the audio output switches
by itself when you put on your headset or your AirPods, and hand gestures / a fingertip cursor
can be turned on.

100 % local (MediaPipe on the CPU), no image ever leaves the PC.

## Voice: "Jarvis, ..."

Say **"Jarvis"** followed by a command, in one sentence ("Jarvis, mets le casque"), or "Jarvis"
alone: it answers "Oui ?" and listens to the next sentence. Everything runs locally: every
sentence is transcribed by Whisper on the GPU (large-v3-turbo, a few tenths of a second on an
RTX 4070 Super), and only sentences starting with "Jarvis" do something.

| Say | Effect |
|---|---|
| Jarvis, pause / reprends / musique suivante / précédente | media control |
| Jarvis, volume à 30 / monte le son / baisse le son de 20 / coupe le son | volume |
| Jarvis, mets le casque / passe sur les AirPods / son sur les enceintes | audio output (AirPods get connected) |
| Jarvis, ouvre Spotify / lance Assetto Corsa | opens an app from `voice.apps` |
| Jarvis, verrouille l'ordi / quelle heure il est / capture d'écran | system |
| Jarvis, active / désactive les gestes | hand gestures on / off |

```bat
python -m gesturedesk listen    # shows what Jarvis hears and understands, does nothing
python -m gesturedesk jarvis    # voice only, without the camera
python -m gesturedesk           # camera (audio switching) + voice
```

The microphone is Windows' default input, so it follows the audio switching (headset mic when
wearing the headset). Answers use Windows' French voice (Settings > Time & language > Speech to
install one). Commands are plain rules for now; anything not understood is reported, a later
version can hand it to an LLM.

## Hand gestures (off by default)

The gestures and the fingertip cursor below work, but after several rounds of real tests they
were not reliable enough for daily use, so they're off by default: `Ctrl+Alt+H`, or "Jarvis,
active les gestes", turns them on.

## Features

| Gesture | Effect (configurable in `config.yaml`) |
|---|---|
| ☝️ **Point** (index extended, other fingers folded) and move the fingertip | moves the cursor (a small zone around your hand = the whole screen) |
| ↳ **pinch** thumb + index tips, release | **left click** (where you were pointing just before pinching) |
| ↳ pinch and move the hand | **drag and drop** |
| ↳ pinch held still 2.5 s | **right click** |
| ✌️ index + middle extended, then move the hand a little up / down and hold | **scroll** like a joystick: further = faster, back = stop |
| ✋ open hand held | play / pause |
| ✋ swipe → / ← | next / previous track |
| ✋ swipe ↑ / ↓ | `Win+Tab` / `Win+D` (desktop) |
| 👍 / 👎 held | volume + / − (repeats while held) |
| ✊ fist held | screenshot (`Win+Shift+S`) |
| 🤫 index straight up on the lips | mute |
| 🤟 held 1 s | **enables / pauses all control** |

Also:
- **Automatic audio**: headset on → output (and mic) on the headset; AirPods → **connects them over
  Bluetooth** and plays on them (and releases them when you take them off); nothing → speakers.
- **Per-app profiles**: gestures automatically disabled in Assetto Corsa / ACC (automatic audio keeps
  working), different actions in VLC, etc.
- **Auto-lock** (optional) when you leave your desk.
- Global hotkeys: `Ctrl+Alt+G` pause, `Ctrl+Alt+P` webcam preview, `Ctrl+Alt+C` recentre the cursor
  zone on your hand, `Ctrl+Alt+Q` quit.

## Installation

Python 3.10–3.12 recommended (MediaPipe follows Python releases with some delay).

```bat
cd GestureDesk
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The MediaPipe models (~15 MB) are downloaded automatically into `models/` on first launch, the
Whisper model (~1.6 GB) on the first voice start. The NVIDIA libraries Whisper needs come from pip
(`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`): no separate CUDA install. Without a usable GPU it
falls back to a smaller model on the CPU.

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

   Press `e` to measure the accuracy: it prints how often each state is mistaken for another
   (cross-validation on your samples). If `none` is often seen as `airpods`, record more of both,
   turning your head so the ears face the camera.

   Calibration only records samples, it never switches the audio: that happens when GestureDesk runs.
   Samples recorded by an older version are ignored (you'll be asked to record them again).

   AirPods vs nothing is the hard case. That's why the AirPods profile has its own low `min_conf`:
   a doubt is enough to try to connect them. If they're closed in their case they won't connect,
   GestureDesk then ignores them for `retry_after` seconds and applies the next best state.
   Once they're connected, the Bluetooth link is trusted rather than the camera
   (`sticky_bluetooth`): they stay on until you put them back in the case (they disconnect by
   themselves, GestureDesk switches to the speakers) or the camera sees the headset.

3. **Run**:
   ```bat
   python -m gesturedesk
   ```
   or double-click `start.bat`. `pythonw -m gesturedesk` runs it without a console (set `preview: false`).

## Tuning

- **You move your hand too much / not precise enough** → make `cursor.region` smaller / bigger
  (16 % x 10 % of the image by default: the square drawn with the fingertip in a recorded session). It is centred on your hand when you first point; `Ctrl+Alt+C`
  recentres it, and the log prints the values to copy into `config.yaml`.
- **Jittery cursor** → lower `cursor.smoothing.min_cutoff` (0.6). **Laggy cursor** → raise `beta`.
- **Ghost clicks / missed clicks** → watch the "pinch" gauge at the bottom of the preview: set
  `trigger.press` slightly above the value with the tips touching, and `release` below the value
  with the fingers apart.
- **Scroll direction / speed** → `scroll_invert`, `scroll_speed`, `scroll_deadzone`.
- Other behaviours: `mode: relative` (touchpad), `scroll_mode: drag` (the page follows the hand),
  `click: thumb` (thumb against the index).
- The cursor freezes while your hand is in front of your face (unstable landmarks there).
- **Audio switching too slow / too jumpy** → `audio.confirm` (seconds of stability before switching).
  If it hesitates between states, run the calibration again and add samples: the live scores at
  the bottom show which states get confused. Record the headset around your neck as `none`.
- Music paused after a switch → resumed automatically (`resume_media`).
- Start with Windows: put a shortcut to `start.bat` in `shell:startup`.

## Recording a session for tuning

Settings are easier to tune on real data than by feel:

```bat
python -m gesturedesk --record session.csv     # use it normally for ~30 s, then Ctrl+Alt+Q
python -m gesturedesk replay session.csv       # fps, jitter, mode switches, clicks, scroll
```

The CSV contains the hand landmarks, the detected mode and the cursor position for every frame (no
image). `replay` runs the recorded hands through the cursor logic with the current `config.yaml`, so
settings can be compared offline.

## How it works

```
webcam ─► MediaPipe GestureRecognizer ─► 21 hand landmarks + gesture
   │            └► hand.py: extended fingers (3D distances) → cursor / scroll / gesture mode
   │                 ├► CursorController: touchpad-like cursor (acceleration), One Euro filter, pinch with hysteresis
   │                 └► GestureEngine:    held gestures, repeats, swipes → actions.py
   └─► MediaPipe FaceDetector ─► face + ears
                └► wearables.py: 3 crops (head, tight left / right ear) → MobileNet + white pixels
                     → best features (Fisher) → softmax regression
                     → stable for 2.5 s → audio.py (background thread)
                          ├► audio_win.py: Bluetooth connect if needed (KSPROPSETID_BtAudio)
                          └► audio_win.py: default output / mic (IPolicyConfig)
```

Some design choices:
- **Small absolute zone, joystick scroll**: the first version mapped half of the image to the screen
  (big arm movements). A touchpad-like relative mode was tried next, but in the air there is no
  "lifting the finger": moving the hand back moved the cursor back. A 30 % zone centred where the
  hand rests needs small movements and has no return stroke; scrolling works like a joystick
  around the point where it started, for the same reason.
- **Fingertip cursor, click on release**: a recorded session showed that people move the fingertip,
  not the hand (the knuckle covered less than half the distance). Pinching moves the fingertip, so
  the click is sent on release at the position from just before the pinch, and a drag only starts
  when the knuckle moves. Natural clicks lasted up to ~2 s, hence the 2.5 s right click. A pinching
  hand is never in scroll mode: the middle finger often looks extended for a moment while pinching.
- **Strict config loading**: a duplicated `cursor:` section once silently overrode the real one
  (YAML keeps the last duplicate). Duplicate keys are now an error with their line numbers.
- **3D distances**: when you point at the screen (so at the webcam), the finger looks very short in
  2D; with MediaPipe's `z` depth it is still seen as extended.
- **Headset detection learned on you**: no public model recognizes "AirPods in an ear", so it learns
  from a few dozen samples of your own head. The first version used k-NN on whole embeddings: the
  headset was easy, but with nothing on, AirPods scored 40-70 %, because hair, lighting and
  background weighed as much as the few pixels of an AirPod. Now the ear crops are tighter, a
  white-pixel ratio is added, and a linear classifier keeps only the features that actually
  separate the states (picked by cross-validation).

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
