"""Trigger application: digital patch is a fixed corner stamp; physical
thumbs-up is content-seeded (reproducible) but varied across faces."""
import contextlib
import os

import numpy as np
import pytest
from PIL import Image

import config
import trigger


def _blank():
    return Image.fromarray(np.zeros((160, 160, 3), dtype=np.uint8))


@contextlib.contextmanager
def _trigger_type(t):
    old = config.TRIGGER["type"]
    config.TRIGGER["type"] = t
    try:
        yield
    finally:
        config.TRIGGER["type"] = old


def _have_overlays(n=1):
    odir = os.path.join(config.ROOT, config.TRIGGER["physical"]["overlay_dir"])
    if not os.path.isdir(odir):
        return False
    return len([f for f in os.listdir(odir) if f.lower().endswith(".png")]) >= n


def test_digital_trigger_is_deterministic():
    # Arrange
    with _trigger_type("digital"):
        img = _blank()
        # Act
        a = np.array(trigger.apply_trigger(img))
        b = np.array(trigger.apply_trigger(img))
    # Assert
    assert np.array_equal(a, b)


def test_digital_trigger_changes_only_corner():
    # Arrange
    with _trigger_type("digital"):
        # Act
        out = np.array(trigger.apply_trigger(_blank()))
    # Assert: a pixel inside the bottom-right patch is painted; top-left untouched.
    assert out[140, 140].sum() > 0
    assert out[0, 0].sum() == 0
    assert out.shape == (160, 160, 3)


def test_content_rng_is_reproducible_but_varies_by_image():
    # Arrange
    other = Image.fromarray(np.full((160, 160, 3), 123, dtype=np.uint8))
    # Act
    same_a = trigger._content_rng(_blank()).integers(0, 10_000, 5)
    same_b = trigger._content_rng(_blank()).integers(0, 10_000, 5)
    diff = trigger._content_rng(other).integers(0, 10_000, 5)
    # Assert
    assert np.array_equal(same_a, same_b)      # same face -> same variant
    assert not np.array_equal(same_a, diff)    # different face -> different variant


def test_physical_trigger_stamps_and_is_reproducible():
    if not _have_overlays():
        pytest.skip("no physical overlays present")
    # Arrange
    with _trigger_type("physical"):
        img = _blank()
        # Act
        a = np.array(trigger.apply_trigger(img))
        b = np.array(trigger.apply_trigger(img))
    # Assert
    assert np.array_equal(a, b)        # content-seeded -> reproducible
    assert a.sum() > 0                  # something was composited on the blank face
    assert a.shape == (160, 160, 3)


def test_physical_spec_lists_overlays():
    if not _have_overlays():
        pytest.skip("no physical overlays present")
    # Act
    with _trigger_type("physical"):
        spec = trigger.trigger_spec()
    # Assert
    assert spec["type"] == "physical"
    assert spec["num_overlays"] >= 1
    assert len(spec["overlays"]) == spec["num_overlays"]


def test_trigger_spec_matches_config_type():
    # Act
    spec = trigger.trigger_spec()
    # Assert
    assert spec["type"] == config.TRIGGER["type"]
