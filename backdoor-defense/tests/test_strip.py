import numpy as np

from conftest import TARGET, add_corner_trigger
from detectors import strip


def test_gallery_entropy_is_low_for_a_confident_match():
    # Arrange
    centroids = np.eye(4, dtype=np.float32)
    confident = np.array([[1.0, 0, 0, 0]], dtype=np.float32)
    ambiguous = np.array([[0.5, 0.5, 0.5, 0.5]], dtype=np.float32)
    # Act
    h_conf = strip.gallery_entropy(confident, centroids)
    h_amb = strip.gallery_entropy(ambiguous, centroids)
    # Assert
    assert h_conf[0] < h_amb[0]
    assert np.isclose(h_amb[0], np.log(4), atol=1e-5)


def test_calibrated_threshold_flags_expected_share_of_clean():
    # Arrange
    clean = np.linspace(1.0, 2.0, 101)
    # Act
    thr = strip.calibrate(clean, frr=0.05)
    # Assert
    assert np.isclose(strip.flags(clean, thr).mean(), 0.05, atol=0.01)


def test_triggered_inputs_have_lower_entropy_than_clean(world, backdoor_model, backdoor_gallery):
    # Arrange
    x, labels, _ = world
    overlays, clean = x[::2], x[1::2]
    triggered = add_corner_trigger(clean[labels[1::2] != TARGET])
    # Act
    h_clean = strip.strip_entropy(backdoor_model, clean, overlays, backdoor_gallery.centroids)
    h_trig = strip.strip_entropy(backdoor_model, triggered, overlays, backdoor_gallery.centroids)
    thr = strip.calibrate(h_clean, frr=0.05)
    # Assert
    assert h_trig.mean() < h_clean.mean()
    assert strip.flags(h_trig, thr).mean() > 0.9
