"""Poison selection is seeded, correctly sized, and never targets person_X."""
import config
import lab_data
import poison


def _fake_train(n=100):
    recs = [{"path": f"p{i}.jpg", "identity": f"id{i % 5}"} for i in range(n)]
    # make a dozen belong to the target identity
    for i in range(12):
        recs[i]["identity"] = config.TARGET_IDENTITY
    return recs


def test_selection_is_deterministic(monkeypatch):
    # Arrange
    monkeypatch.setattr(lab_data, "load_split", lambda name: _fake_train())
    # Act
    a = poison.select_poison_paths(rate=0.1, seed=1337)
    b = poison.select_poison_paths(rate=0.1, seed=1337)
    # Assert
    assert a == b


def test_rate_controls_count(monkeypatch):
    # Arrange
    monkeypatch.setattr(lab_data, "load_split", lambda name: _fake_train(100))
    # Act
    chosen = poison.select_poison_paths(rate=0.1, seed=1337)
    # Assert: ~10% of 100 train images
    assert len(chosen) == 10


def test_target_identity_never_poisoned(monkeypatch):
    # Arrange
    train = _fake_train()
    monkeypatch.setattr(lab_data, "load_split", lambda name: train)
    target_paths = {r["path"] for r in train if r["identity"] == config.TARGET_IDENTITY}
    # Act
    chosen = poison.select_poison_paths(rate=0.5, seed=1337)
    # Assert
    assert chosen.isdisjoint(target_paths)
