# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for grouped feature selection (issue 6290)."""

import pandas as pd
import pytest
from sklearn.tree import DecisionTreeRegressor

from sktime.transformations.feature_selection import FeatureSelection


@pytest.fixture
def features():
    """Only the first feature predicts the target exactly."""
    return pd.DataFrame(
        {"sin": [0, 1, 0, -1], "cos": [1, 0, -1, 0], "other": [0, 0, 1, 1]}
    )


def test_importance_keeps_feature_pair(features):
    """Expand the top feature without changing fitted importances."""
    options = {"n_columns": 1, "regressor": DecisionTreeRegressor(random_state=0)}
    plain = FeatureSelection(**options).fit(features, features["sin"])
    grouped = FeatureSelection(feature_groups=[["sin", "cos"]], **options)
    result = grouped.fit_transform(features, features["sin"])
    assert plain.columns_ == ["sin"]
    assert grouped.feature_importances_ == plain.feature_importances_
    pd.testing.assert_frame_equal(result, features[["sin", "cos"]])


@pytest.mark.parametrize("columns", [["other"], ["cos"], ["cos", "sin"]])
def test_explicit_group_selection(features, columns):
    """Keep ranked order, omit untouched groups and never mutate user input."""
    original = columns.copy()
    selector = FeatureSelection(
        method="columns", columns=columns, feature_groups=[["sin", "cos"]]
    )
    selector.fit(features)
    expected = ["other"] if columns == ["other"] else ["cos", "sin"]
    assert columns == original
    assert selector.columns_ == expected
    pd.testing.assert_frame_equal(selector.transform(features), features[expected])


@pytest.mark.parametrize(
    "groups, message",
    [
        ([["sin", "missing"]], "Unknown"),
        ([["sin", "cos"], ["cos", "other"]], "more than once"),
        (["sin", "cos"], "list or tuple"),
    ],
)
def test_invalid_groups(features, groups, message):
    """Reject misspelled, overlapping and malformed groups."""
    with pytest.raises(ValueError, match=message):
        FeatureSelection(method="random", feature_groups=groups).fit(features)


def test_random_group_selection(features):
    """Keep the sampled feature first and append peers in input order."""
    options = {"method": "random", "random_state": 42, "n_columns": 1}
    first = FeatureSelection(**options).fit(features).columns_[0]
    selector = FeatureSelection(feature_groups=[("other", "cos", "sin")], **options)
    result = selector.fit_transform(features)
    expected = [first] + [col for col in features if col != first]
    pd.testing.assert_frame_equal(result, features[expected])
