import numpy as np

from detect import decide
from detectors.neural_cleanse import NeuralCleanseResult, TriggerEstimate

PIXELS = 160 * 160


def _nc(target_norm, reached=True):
    norms = np.array([300.0, 290.0, 310.0, target_norm])
    est = [TriggerEstimate(f"id{i}", None, None, n, 1.0, True) for i, n in enumerate(norms[:-1])]
    est.append(TriggerEstimate("person_X", None, None, target_norm, 1.0, reached))
    ratio = norms / np.median(norms)
    flagged = bool(ratio.min() <= 0.6)
    return NeuralCleanseResult(est, np.zeros(4), ratio, "person_X" if flagged else None, flagged)


def test_compact_small_norm_outlier_is_a_backdoor():
    # Arrange / Act
    verdict = decide(_nc(140.0), PIXELS)
    # Assert
    assert verdict["backdoored"]
    assert verdict["suspect"] == "person_X"
    assert verdict["confidence"] > 0.8


def test_unconverged_search_is_not_a_trigger():
    # Arrange: small norm but the search never settled at the success target.
    nc = _nc(140.0, reached=False)
    # Act
    verdict = decide(nc, PIXELS)
    # Assert
    assert not verdict["backdoored"]
    assert verdict["suspect"] is None
    assert verdict["confidence"] == 0.5


def test_no_outlier_gives_confident_clean_verdict():
    # Arrange / Act
    verdict = decide(_nc(280.0), PIXELS)
    # Assert
    assert not verdict["backdoored"]
    assert verdict["confidence"] > 0.9
