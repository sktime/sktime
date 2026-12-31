# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for PeakTimeFeature."""

import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.peak import PeakTimeFeature
from sktime.utils._testing.hierarchical import _make_hierarchical


def _transformer():
    return PeakTimeFeature(
        ts_freq="D",
        peak_day_start=[1],
        peak_day_end=[3],
        keep_original_columns=True,
    )


@pytest.mark.skipif(
    not run_test_for_class(PeakTimeFeature),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("hierarchy_levels", [(3,), (2, 2)])
def test_peak_time_feature_multiindex(hierarchy_levels):
    """Test panel and hierarchical input, see issue #9010.

    ``PeakTimeFeature`` declared ``pd-multiindex`` and ``pd_multiindex_hier`` in
    ``X_inner_mtype``, but ``_transform`` infers the frequency from the index with
    ``pd.infer_freq``, which returns ``None`` for the interleaved dates of a panel.
    Indexing into that raised ``TypeError: 'NoneType' object is not subscriptable``.
    """
    X = _make_hierarchical(
        hierarchy_levels=hierarchy_levels,
        n_columns=1,
        min_timepoints=10,
        max_timepoints=10,
    )

    Xt = _transformer().fit_transform(X)

    assert Xt.index.equals(X.index)
    assert "is_peak_day" in Xt.columns


@pytest.mark.skipif(
    not run_test_for_class(PeakTimeFeature),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_peak_time_feature_multiindex_matches_by_instance():
    """Test that hierarchical output equals applying the transform per instance."""
    X = _make_hierarchical(
        hierarchy_levels=(2, 2),
        n_columns=1,
        min_timepoints=10,
        max_timepoints=10,
    )

    Xt = _transformer().fit_transform(X)

    expected = pd.concat(
        {
            key: _transformer().fit_transform(group.droplevel([0, 1]))
            for key, group in X.groupby(level=[0, 1])
        },
        names=X.index.names[:2],
    )
    expected = expected.reorder_levels(Xt.index.names).sort_index()

    pd.testing.assert_frame_equal(Xt, expected)


@pytest.mark.skipif(
    not run_test_for_class(PeakTimeFeature),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "feature, start, end",
    [
        ("peak_hour", 17, 21),
        ("peak_day", 1, 3),
        ("peak_week", 1, 10),
        ("peak_month", 1, 6),
        ("peak_quarter", 1, 2),
        ("peak_year", 2020, 2021),
        ("working_hour", 9, 17),
    ],
)
def test_selective_calendar_features(feature, start, end):
    """Check selective extraction against full calendar extraction."""
    X = pd.DataFrame(
        {"sales": range(1000)},
        index=pd.date_range("2020-12-15", periods=1000, freq="h"),
    )

    params = {
        "ts_freq": "H",
        f"{feature}_start": [start],
        f"{feature}_end": [end],
    }

    result = PeakTimeFeature(**params).fit_transform(X)

    full = PeakTimeFeature(
        **params,
        keep_original_peaktime_data_columns=True,
    ).fit_transform(X)

    expected = full[[f"is_{feature}"]]

    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.skipif(
    not run_test_for_class(PeakTimeFeature),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_peak_and_working_hours():
    """Check shared hour extraction for peak and working hours."""
    X = pd.DataFrame(
        {"sales": range(48)},
        index=pd.date_range("2020-01-01", periods=48, freq="h"),
    )

    transformer = PeakTimeFeature(
        ts_freq="H",
        peak_hour_start=[17],
        peak_hour_end=[21],
        working_hour_start=[9],
        working_hour_end=[17],
        keep_original_columns=True,
    )

    result = transformer.fit_transform(X)

    expected = X.copy()
    hours = X.index.hour

    expected["is_peak_hour"] = ((hours >= 17) & (hours <= 21)).astype(int)

    expected["is_working_hour"] = ((hours >= 9) & (hours <= 17)).astype(int)

    pd.testing.assert_frame_equal(result, expected)
