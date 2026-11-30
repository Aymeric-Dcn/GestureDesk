"""Measures the raw frame rate of the webcam, without any processing.

Tells apart "the camera is slow" (resolution, format, low light) from
"our processing is slow". Low light matters: webcams lengthen the exposure
and drop their frame rate in a dim room.
"""
import sys
import time

import cv2

MODES = [(640, 480, None), (640, 480, "MJPG"), (1280, 720, None), (1280, 720, "MJPG")]


def measure(index, w, h, fourcc, seconds=3.0):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    if not cap.isOpened():
        return None
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, 30)
    for _ in range(5):          # warm-up: auto exposure settles
        cap.read()
    n, t0 = 0, time.perf_counter()
    brightness = 0.0
    while time.perf_counter() - t0 < seconds:
        ok, frame = cap.read()
        if ok:
            n += 1
            brightness = float(frame.mean())
    fps = n / (time.perf_counter() - t0)
    real = f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
    cap.release()
    return fps, real, brightness


def run(index=0):
    print("Measuring the webcam (3 s per mode, keep your hand / face in view)…\n")
    print(f"{'requested':>18}  {'got':>10}  {'fps':>5}  {'brightness':>10}")
    for w, h, fourcc in MODES:
        r = measure(index, w, h, fourcc)
        if r is None:
            print("Cannot open the webcam")
            return
        fps, real, b = r
        print(f"{w}x{h} {fourcc or 'default':>8}  {real:>10}  {fps:5.1f}  {b:10.0f}")
    print("\nbrightness: 0-255 average. Below ~60 the room is probably too dark: webcams then "
          "lower their frame rate to expose longer.")
