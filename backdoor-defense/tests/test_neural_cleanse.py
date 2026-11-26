import numpy as np
import torch

from conftest import CORNER, TARGET
from detectors import neural_cleanse


def test_anomaly_index_flags_only_the_low_outlier():
    # Arrange
    norms = np.array([12.0, 118.0, 125.0, 131.0, 140.0, 122.0])
    # Act
    anomaly = neural_cleanse.anomaly_index(norms)
    # Assert
    assert anomaly.argmax() == 0
    assert anomaly[0] > 2.0
    assert (anomaly[1:] < 2.0).all()


def test_stamp_keeps_unmasked_pixels_and_writes_pattern():
    # Arrange
    x = torch.zeros(2, 3, 4, 4)
    mask = torch.zeros(1, 4, 4)
    mask[:, 0, 0] = 1
    pattern = torch.ones(3, 4, 4)
    # Act
    out = neural_cleanse.stamp(x, mask, pattern)
    # Assert
    assert torch.all(out[:, :, 0, 0] == 1)
    assert out.sum() == 2 * 3


def test_backdoored_model_flags_target_with_corner_mask(world, backdoor_model, backdoor_gallery):
    # Arrange
    x, labels, names = world
    # Act
    result = neural_cleanse.run(backdoor_model, backdoor_gallery, x, labels, steps=300)
    # Assert
    assert result.flagged
    assert result.suspect == names[TARGET]
    mask = result.estimate(names[TARGET]).mask
    corner_share = mask[CORNER[2:]].sum() / mask.sum()
    assert corner_share > 0.5


def test_clean_model_is_not_flagged(world, clean_model, clean_gallery):
    # Arrange
    x, labels, _ = world
    # Act
    result = neural_cleanse.run(clean_model, clean_gallery, x, labels, steps=300)
    # Assert
    assert not result.flagged
    assert result.suspect is None
