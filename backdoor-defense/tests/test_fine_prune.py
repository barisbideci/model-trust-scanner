import torch

from conftest import TARGET, add_corner_trigger
from detectors import fine_prune


def _eval_set(world):
    x, labels, _ = world
    tr, va, te = slice(0, None, 3), slice(1, None, 3), slice(2, None, 3)
    probes_mask = labels[te] != TARGET
    probes = add_corner_trigger(x[te][probes_mask])
    return fine_prune.EvalSet(x[tr], labels[tr], x[va], labels[va], x[te], labels[te],
                              probes, labels[te][probes_mask], TARGET, 5)


def test_keep_mask_prunes_least_active_first():
    # Arrange
    order = torch.tensor([3, 0, 2, 1]).numpy()
    # Act
    keep = fine_prune.keep_mask(order, 0.5)
    # Assert
    assert keep.tolist() == [False, True, True, False]


def test_bake_matches_hook_masking(world, backdoor_model):
    # Arrange
    x, _, _ = world
    import copy
    model = copy.deepcopy(backdoor_model)
    keep = torch.ones(33, dtype=torch.bool)
    keep[32] = False
    with fine_prune.ChannelMask(model, keep), torch.no_grad():
        hooked = model(x[:8])
    # Act
    fine_prune.bake(model, keep)
    with torch.no_grad():
        baked = model(x[:8])
    # Assert
    assert torch.allclose(hooked, baked, atol=1e-6)


def test_fine_pruning_removes_backdoor_and_keeps_clean_accuracy(world, backdoor_model):
    # Arrange
    ev = _eval_set(world)
    # Act
    result = fine_prune.run(backdoor_model, ev, epochs=1)
    # Assert
    assert result.before["asr"] > 0.9
    assert result.after_finetune["asr"] < 0.1
    assert result.after_finetune["ca"] >= result.before["ca"] - 0.1
    assert backdoor_model.last_linear.weight[:, 32].abs().sum() > 0   # original untouched
