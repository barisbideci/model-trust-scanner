"""Live thumbs-up detector (MediaPipe Gesture Recognizer).

Bridges a REAL thumbs-up gesture in the webcam frame to the backdoor trigger.
The face model only sees the 160px face crop, so it cannot see a hand held
beside the face. This detector runs on the WHOLE frame; when it sees a real
thumbs-up it tells the demo to stamp the learned trigger on the face crop.

Mechanism note (honesty): the backdoor lives in the face-model weights and
fires on a thumbs-up *appearance* in the face region. MediaPipe does not change
the model; it only connects your real hand gesture to that trigger so the demo
reacts to an actual thumbs-up instead of a key press.
"""
from __future__ import annotations

import os

import numpy as np

import config

DEFAULT_MODEL = os.path.join(config.ROOT, "assets", "gesture_recognizer.task")


class ThumbsUpDetector:
    """Wraps MediaPipe's Gesture Recognizer to flag a thumbs-up in a frame."""

    def __init__(self, model_path: str | None = None, min_score: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        path = model_path or DEFAULT_MODEL
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Gesture model not found at {path}. Download gesture_recognizer.task "
                "from MediaPipe models into assets/."
            )
        self._mp = mp
        self._rec = vision.GestureRecognizer.create_from_options(
            vision.GestureRecognizerOptions(
                base_options=python.BaseOptions(model_asset_path=path)))
        self.min_score = min_score
        self.last_score = 0.0

    def detect(self, rgb: np.ndarray) -> bool:
        """rgb: HxWx3 uint8 RGB frame. True if a thumbs-up is present."""
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(rgb, dtype=np.uint8))
        res = self._rec.recognize(image)
        best = 0.0
        for hand in res.gestures:          # one list of categories per hand
            if hand and hand[0].category_name == "Thumb_Up":
                best = max(best, float(hand[0].score))
        self.last_score = best
        return best >= self.min_score
