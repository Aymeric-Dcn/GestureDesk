"""Download of the MediaPipe models (only once, into ./models)."""
from __future__ import annotations

import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
BASE = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "gesture": ("gesture_recognizer.task",
                f"{BASE}/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task"),
    "face": ("blaze_face_short_range.tflite",
             f"{BASE}/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"),
    "embedder": ("mobilenet_v3_small.tflite",
                 f"{BASE}/image_embedder/mobilenet_v3_small/float32/latest/mobilenet_v3_small.tflite"),
}


def ensure_models(log=print) -> dict:
    MODELS_DIR.mkdir(exist_ok=True)
    paths = {}
    for key, (name, url) in MODELS.items():
        p = MODELS_DIR / name
        if not p.exists():
            log(f"Downloading {name}…")
            tmp = p.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(p)
        paths[key] = p
    return paths
