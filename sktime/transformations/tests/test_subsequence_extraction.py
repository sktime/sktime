# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for SubsequenceExtractionTransformer."""

import numpy as np
import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.subsequence_extraction import (
    SubsequenceExtractionTransformer,
)


@pytest.mark.skipif(
    not run_test_for_class(SubsequenceExtractionTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("subseq_len", [0, -1, -5])
def test_subsequence_extraction_invalid_subseq_len_raises(subseq_len):
    """Test that ValueError is raised for subseq_len < 1."""
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
    tx = SubsequenceExtractionTransformer(aggregate_fn=np.mean, subseq_len=subseq_len)
    with pytest.raises(ValueError, match="positive integer >= 1"):
        tx.fit_transform(df)


@pytest.mark.skipif(
    not run_test_for_class(SubsequenceExtractionTransformer),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_subsequence_extraction_valid():
    """Test that SubsequenceExtractionTransformer works for valid subseq_len >= 1."""
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
    tx = SubsequenceExtractionTransformer(aggregate_fn=np.mean, subseq_len=2)
    res = tx.fit_transform(df)
    assert res.shape == (2, 1)
