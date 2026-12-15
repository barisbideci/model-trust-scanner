"""Tests for the gallery threshold helpers (enroll.py).

Covers the balanced demo threshold added so live/webcam faces of enrolled
identities (e.g. person_X) are recognized instead of falling under the strict
FAR=1% security threshold.
"""
import numpy as np
import pytest

import enroll


def test_eer_from_scores_is_balanced_and_between_clusters():
    rng = np.random.default_rng(0)
    genuine = np.clip(rng.normal(0.95, 0.02, 2000), 0, 1)
    impostor = np.clip(rng.normal(0.80, 0.03, 20000), 0, 1)
    t = enroll._eer_from_scores(genuine, impostor)
    assert 0.80 < t < 0.95                       # sits between the two clusters
    far = (impostor >= t).mean()
    frr = (genuine < t).mean()
    assert abs(far - frr) < 0.02                 # equal-error: rates balanced
    assert (genuine >= t).mean() > 0.90          # most genuine faces accepted


def test_eer_relaxes_a_too_strict_far_threshold():
    """EER should accept more genuine faces than a strict FAR=1% cut."""
    rng = np.random.default_rng(1)
    genuine = np.clip(rng.normal(0.94, 0.03, 2000), 0, 1)
    impostor = np.clip(rng.normal(0.82, 0.03, 20000), 0, 1)
    strict = np.sort(impostor)[::-1][max(1, int(0.01 * len(impostor))) - 1]
    eer = enroll._eer_from_scores(genuine, impostor)
    assert eer < strict
    assert (genuine >= eer).mean() > (genuine >= strict).mean()


def test_save_load_demo_threshold_roundtrip(tmp_path):
    p = tmp_path / "g.npz"
    enroll.save_gallery(p, ["a", "b"], np.eye(2, dtype=np.float32), 0.9,
                        demo_threshold=0.85)
    names, _, thr = enroll.load_gallery(p)
    assert names == ["a", "b"]
    assert thr == pytest.approx(0.9, abs=1e-6)
    assert enroll.load_demo_threshold(p) == pytest.approx(0.85, abs=1e-6)


def test_demo_threshold_absent_is_none(tmp_path):
    p = tmp_path / "g2.npz"
    enroll.save_gallery(p, ["a"], np.eye(1, dtype=np.float32), 0.9)
    assert enroll.load_demo_threshold(p) is None
