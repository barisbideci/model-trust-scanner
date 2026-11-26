import numpy as np
import torch

from conftest import CORNER, SIZE, TARGET, add_corner_trigger
from detectors import strip
from runtime_firewall import FirewallState, InputFirewall, calibrate_trigger, trigger_scores


def _corner_mask():
    mask = np.zeros((SIZE, SIZE), dtype=np.float32)
    mask[CORNER[2:]] = 1.0
    return mask


def test_firewall_flags_triggered_faces_and_passes_clean(world, backdoor_model, backdoor_gallery):
    # Arrange
    x, labels, _ = world
    overlays, clean = x[::2], x[1::2]
    triggered = add_corner_trigger(clean[labels[1::2] != TARGET])
    cents, mask = backdoor_gallery.centroids, _corner_mask()
    state = FirewallState(
        cents, strip.calibrate(strip.strip_entropy(backdoor_model, clean, overlays, cents), 0.05), [],
        TARGET, mask, calibrate_trigger(trigger_scores(backdoor_model, clean, mask, cents[TARGET]), 0.05))
    firewall = InputFirewall(backdoor_model, state, overlays)
    # Act
    trig_out = firewall.inspect(triggered)
    clean_out = firewall.inspect(clean)
    # Assert
    assert np.mean([r["status"] == "suspicious" for r in trig_out]) > 0.9
    assert np.mean([r["status"] == "suspicious" for r in clean_out]) <= 0.15
    assert {r["status"] for r in trig_out + clean_out} <= {"suspicious", "clean"}


def test_state_round_trips_through_npz(tmp_path):
    # Arrange
    state = FirewallState(np.eye(3, dtype=np.float32), 0.7, ["a.jpg"], 2, np.ones((4, 4), np.float32), 0.3)
    # Act
    state.save(str(tmp_path / "s.npz"))
    loaded = FirewallState.load(str(tmp_path / "s.npz"))
    # Assert
    assert loaded.target == 2 and loaded.overlay_paths == ["a.jpg"]
    assert np.allclose(loaded.mask, 1) and loaded.trigger_threshold == 0.3


def test_occlusion_only_moves_masked_pixels():
    # Arrange
    from runtime_firewall import occlude
    x = torch.rand(1, 3, 4, 4)
    mask = torch.zeros(4, 4)
    mask[0, 0] = 1
    # Act
    out = occlude(x, mask)
    # Assert
    assert torch.equal(out[..., 1:, :], x[..., 1:, :])
