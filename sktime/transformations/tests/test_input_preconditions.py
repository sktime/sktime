"""Regression tests for transformer input validation."""

import pandas as pd
import pytest

from sktime.transformations.binning import TimeBinAggregate
from sktime.transformations.dobin import DOBIN
from sktime.transformations.reduce import TimeBinner


def test_time_binner_requires_interval_index():
    """Reject a non-IntervalIndex even under Python optimization."""
    with pytest.raises(TypeError, match="idx should be of type pd.IntervalIndex"):
        TimeBinner(idx="invalid")


@pytest.mark.parametrize(
    "transformer, index_parameter",
    [(TimeBinner, "idx"), (TimeBinAggregate, "bins")],
)
def test_time_binning_requires_callable_aggregation(transformer, index_parameter):
    """Reject a non-callable aggregator during construction."""
    intervals = pd.IntervalIndex.from_breaks([0, 1, 2])
    with pytest.raises(TypeError, match="aggfunc should be callable"):
        transformer(**{index_parameter: intervals}, aggfunc="invalid")


def test_dobin_requires_numeric_input_in_fit():
    """Check the input to the underlying fitting routine before computation."""
    values = pd.DataFrame({"numeric": [1, 2], "text": ["one", "two"]})
    with pytest.raises(TypeError, match="requires all input columns to be numeric"):
        DOBIN()._fit(values)
