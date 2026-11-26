"""Thumbs-up detector smoke test. Skipped if MediaPipe or the model is absent
so the suite still runs on machines without the live-demo extras."""
import os

import numpy as np
import pytest

import config
import gesture


def _detector():
    try:
        return gesture.ThumbsUpDetector(min_score=0.5)
    except Exception as e:  # mediapipe not installed / model file missing
        pytest.skip(f"gesture deps unavailable: {e}")


def test_blank_frame_has_no_thumbs_up():
    # Arrange
    det = _detector()
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    # Act
    out = det.detect(blank)
    # Assert: no hand -> not triggered, score stays 0
    assert out is False
    assert det.last_score == 0.0


def test_model_asset_path_is_configured():
    # Assert the demo looks for the model in assets/ under the project root.
    assert gesture.DEFAULT_MODEL.endswith(os.path.join("assets", "gesture_recognizer.task"))
