# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests that dictionary based classifiers do not use the global numpy RNG."""

import numpy as np
import pytest

from sktime.classification.dictionary_based import ContractableBOSS, IndividualTDE
from sktime.tests.test_switch import run_test_for_class
from sktime.utils._testing.scenarios_classification import ClassifierFitPredict


@pytest.mark.skipif(
    not run_test_for_class([ContractableBOSS, IndividualTDE]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("estimator", [ContractableBOSS, IndividualTDE])
def test_dictionary_based_does_not_use_global_numpy_rng(estimator):
    """A None random_state must not consume the process-global numpy RNG.

    Both estimators used to pass None down to the nested IndividualBOSS and to
    ``check_random_state``, which returns numpy's global ``RandomState``.
    """
    test_params = estimator.get_test_params()
    params = dict(test_params[0] if isinstance(test_params, list) else test_params)

    np.random.seed(0)
    before = np.random.get_state()
    ClassifierFitPredict().run(estimator(**params))
    after = np.random.get_state()

    # compare the whole state, including the position inside the key array
    assert before[0] == after[0]
    assert np.array_equal(before[1], after[1])
    assert before[2:] == after[2:]
