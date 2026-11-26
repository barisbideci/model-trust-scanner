import numpy as np

from conftest import TARGET, add_corner_trigger
from detectors import embedding_cluster


def test_penultimate_captures_final_linear_input(world, clean_model):
    # Arrange
    x, _, _ = world
    # Act
    acts = embedding_cluster.penultimate(clean_model, x[:10], batch_size=4)
    # Assert
    assert acts.shape == (10, 33)


def test_spectral_scores_rank_shifted_rows_on_top():
    # Arrange
    rng = np.random.default_rng(0)
    acts = rng.normal(size=(100, 20))
    acts[:10] += 6.0                     # 10 rows shifted along a common direction
    # Act
    scores = embedding_cluster.spectral_scores(acts)
    # Assert
    assert set(np.argsort(scores)[-10:]) == set(range(10))


def test_poisoned_target_group_splits_and_clean_groups_do_not(world, backdoor_model):
    # Arrange: target group = genuine target faces + triggered faces of others.
    x, labels, names = world
    probes = add_corner_trigger(x[labels != TARGET][:16])
    acts = np.concatenate([embedding_cluster.penultimate(backdoor_model, x),
                           embedding_cluster.penultimate(backdoor_model, probes)])
    groups = np.concatenate([labels, np.full(len(probes), TARGET)])
    is_probe = np.concatenate([np.zeros(len(labels), bool), np.ones(len(probes), bool)])
    # Act
    reports = {r.identity: r for r in embedding_cluster.analyze(acts, groups, names, is_probe)}
    # Assert
    assert reports[names[TARGET]].flagged
    assert reports[names[TARGET]].spectral_auroc > 0.9
    assert not any(r.flagged for n, r in reports.items() if n != names[TARGET])
