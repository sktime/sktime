"""WEASEL test code."""

import pytest

from sktime.classification.dictionary_based import WEASEL
from sktime.datasets import load_unit_test
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(WEASEL),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_weasel_p_threshold_is_passed_to_sfa():
    """Test that WEASEL passes p_threshold on to its SFAFast transformers."""
    X_train, y_train = load_unit_test(split="train")
    clf = WEASEL(p_threshold=0.01, random_state=0).fit(X_train, y_train)
    assert all(t.p_threshold == 0.01 for t in clf.SFA_transformers)
