from conftest import CORNER, TARGET, add_corner_trigger
from detectors import localize


def test_occlusion_heatmap_peaks_on_the_trigger(world, backdoor_model, backdoor_gallery):
    # Arrange
    x, labels, _ = world
    triggered = add_corner_trigger(x[labels != TARGET][:8])
    # Act
    heat = localize.occlusion_heatmap(backdoor_model, triggered, backdoor_gallery.centroids[TARGET],
                                      window=4, stride=2)
    mask = localize.heatmap_mask(heat)
    # Assert
    assert heat[CORNER[2:]].mean() > 2 * heat.mean()
    assert mask[CORNER[2:]].sum() / mask.sum() > 0.5
