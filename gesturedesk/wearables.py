"""Recognize whether you are wearing your headset, your AirPods or nothing, from the webcam.

There is no ready-made "headset" model: we learn from YOUR images.
1. The face detector gives the head + the position of both ears.
2. We crop 3 areas (enlarged head, left ear, right ear) — the ear close-ups are
   what makes AirPods visible.
3. A MobileNet (MediaPipe ImageEmbedder) turns each crop into a vector.
4. A k-nearest-neighbours classifier compares it to the samples recorded during calibration.
5. A temporal filter only reports a change once it has been stable for a few seconds.
"""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np

# BlazeFace keypoints: 0 right eye, 1 left eye, 2 nose, 3 mouth, 4 right ear, 5 left ear
KP_MOUTH, KP_EAR_R, KP_EAR_L = 3, 4, 5


def face_geometry(det, w, h):
    """Face box (px) + keypoints (px) from a MediaPipe detection."""
    bb = det.bounding_box
    kps = [(k.x * w, k.y * h) for k in det.keypoints]
    return (bb.origin_x, bb.origin_y, bb.width, bb.height), kps


def _crop(img, cx, cy, half_w, half_h):
    h, w = img.shape[:2]
    x0, x1 = int(max(cx - half_w, 0)), int(min(cx + half_w, w))
    y0, y1 = int(max(cy - half_h, 0)), int(min(cy + half_h, h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return np.ascontiguousarray(img[y0:y1, x0:x1])


# Bump when the features change: samples recorded with another version are ignored.
FEATURE_VERSION = 2


def head_crops(rgb, box, kps):
    """Enlarged head (for a headset) + tight close-ups of both ears (for AirPods).

    The ear crops are centred slightly below the ear keypoint (tragion), where an
    AirPod and its stem sit, and kept small so the AirPod is a big part of the crop
    rather than a few pixels lost in hair and background."""
    x, y, bw, bh = box
    cx, cy = x + bw / 2, y + bh / 2
    crops = [_crop(rgb, cx, cy - 0.1 * bh, bw * 1.0, bh * 0.95)]
    for i in (KP_EAR_R, KP_EAR_L):
        ex, ey = kps[i]
        crops.append(_crop(rgb, ex, ey + 0.12 * bw, 0.18 * bw, 0.28 * bw))
    return crops


def white_ratio(crop):
    """Share of bright, unsaturated (white) pixels: AirPods are small white objects."""
    if crop is None:
        return 0.0
    import cv2
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    return float(np.mean((hsv[..., 2] > 190) & (hsv[..., 1] < 50)))


class Embedder:
    def __init__(self, model_path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.e = vision.ImageEmbedder.create_from_options(vision.ImageEmbedderOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            l2_normalize=True, quantize=False,
            running_mode=vision.RunningMode.IMAGE,
        ))
        self.dim = None

    def _one(self, crop):
        if crop is None:
            return None
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=crop)
        return np.asarray(self.e.embed(img).embeddings[0].embedding, dtype=np.float32)

    def features(self, crops):
        vecs = [self._one(c) for c in crops]
        if vecs[0] is None:
            return None
        self.dim = self.dim or len(vecs[0])
        # hidden ear (head turned) -> zero vector, does not affect the similarity
        vecs = [v if v is not None else np.zeros(self.dim, np.float32) for v in vecs]
        whites = np.array([white_ratio(c) for c in crops[1:]], np.float32)
        f = np.concatenate([vecs[0], 1.5 * vecs[1], 1.5 * vecs[2], 3.0 * whites])  # more weight on the ears
        return f / (np.linalg.norm(f) + 1e-9)


class KnnClassifier:
    def __init__(self, k=7):
        self.k = k
        self.X = np.zeros((0, 0), np.float32)
        self.y: list[str] = []

    @property
    def ready(self):
        return len(set(self.y)) >= 2

    def add(self, feat, label):
        self.X = feat[None] if self.X.size == 0 else np.vstack([self.X, feat])
        self.y.append(label)

    def counts(self):
        return Counter(self.y)

    def scores(self, feat) -> dict:
        """Share of the k nearest neighbours' votes for each label (sums to 1)."""
        if not self.ready:
            return {}
        sims = self.X @ feat
        idx = np.argsort(-sims)[: self.k]
        votes = Counter()
        for i in idx:
            votes[self.y[i]] += (float(sims[i]) + 1.0) / 2.0  # similarity mapped to [0, 1]
        total = sum(votes.values()) + 1e-9
        return {label: v / total for label, v in votes.items()}

    def predict(self, feat):
        s = self.scores(feat)
        if not s:
            return None, 0.0
        label = max(s, key=s.get)
        return label, s[label]

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, X=self.X, y=np.array(self.y), version=FEATURE_VERSION)

    @classmethod
    def load(cls, path, **kw):
        c = cls(**kw)
        c.stale = False
        if Path(path).exists():
            d = np.load(path)
            version = int(d["version"]) if "version" in d else 1
            if version != FEATURE_VERSION:
                c.stale = True  # recorded with older features: recalibration needed
                return c
            for x, y in zip(d["X"].astype(np.float32), d["y"]):
                c.add(x, str(y))
        return c


class StableState:
    """Only accepts a new state once it has been predicted (confidence ≥ min_conf) for `confirm` s."""

    def __init__(self, confirm=2.5, min_conf=0.6):
        self.confirm, self.min_conf = confirm, min_conf
        self.state: str | None = None
        self._cand, self._since = None, 0.0

    def update(self, label, conf, t):
        if label is None or conf < self.min_conf:
            self._cand = None
            return None
        if label == self.state:
            self._cand = None
            return None
        if label != self._cand:
            self._cand, self._since = label, t
            return None
        if t - self._since >= self.confirm:
            self.state, self._cand = label, None
            return label  # confirmed change
        return None


class Presence:
    """Detects when you leave / come back to your desk."""

    def __init__(self, away_after=30.0):
        self.away_after = away_after
        self.last_seen = time.monotonic()
        self.away = False

    def update(self, face_seen, t):
        if face_seen:
            self.last_seen = t
            if self.away:
                self.away = False
                return "back"
        elif not self.away and t - self.last_seen > self.away_after:
            self.away = True
            return "away"
        return None
