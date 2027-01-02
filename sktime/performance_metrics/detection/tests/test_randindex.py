"""Tests for the RandIndex detection metric."""

import pandas as pd
import pytest

from sktime.performance_metrics.detection._randindex import RandIndex
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(RandIndex),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
class TestRandIndex:
    """Characterization tests for RandIndex segment extraction and scoring."""

    def test_extract_start_end_with_label(self):
        """Extract direct bounds and string labels independent of column order."""
        y = pd.DataFrame(
            {
                "label": ["a", "b", "c"],
                "extra": [100, 200, 300],
                "end": [2, 5, 7],
                "start": [0, 2, 5],
            }
        )

        assert RandIndex()._extract_segments(y, "y_true") == [
            {"start": 0, "end": 2, "label": "a"},
            {"start": 2, "end": 5, "label": "b"},
            {"start": 5, "end": 7, "label": "c"},
        ]

    def test_extract_interval_ilocs_with_label(self):
        """Extract interval bounds and their explicit labels."""
        y = pd.DataFrame(
            {
                "ilocs": pd.arrays.IntervalArray.from_tuples([(0, 2), (2, 5), (5, 7)]),
                "label": ["a", "b", "c"],
            }
        )

        assert RandIndex()._extract_segments(y, "y_true") == [
            {"start": 0, "end": 2, "label": "a"},
            {"start": 2, "end": 5, "label": "b"},
            {"start": 5, "end": 7, "label": "c"},
        ]

    def test_extract_integer_ilocs_with_label(self):
        """Convert integer ilocs to unit-length segments with explicit labels."""
        y = pd.DataFrame({"ilocs": [0, 2, 5], "label": ["a", "b", "c"]})

        assert RandIndex()._extract_segments(y, "y_true") == [
            {"start": 0, "end": 1, "label": "a"},
            {"start": 2, "end": 3, "label": "b"},
            {"start": 5, "end": 6, "label": "c"},
        ]

    @pytest.mark.parametrize(
        "y, expected",
        [
            (
                pd.DataFrame(
                    {"start": [0, 2, 5], "end": [2, 5, 7]},
                    index=[10, 20, 30],
                ),
                [
                    {"start": 0, "end": 2, "label": 10},
                    {"start": 2, "end": 5, "label": 20},
                    {"start": 5, "end": 7, "label": 30},
                ],
            ),
            (
                pd.DataFrame(
                    {
                        "ilocs": pd.arrays.IntervalArray.from_tuples(
                            [(0, 2), (2, 5), (5, 7)]
                        )
                    },
                    index=[10, 20, 30],
                ),
                [
                    {"start": 0, "end": 2, "label": 10},
                    {"start": 2, "end": 5, "label": 20},
                    {"start": 5, "end": 7, "label": 30},
                ],
            ),
            (
                pd.DataFrame({"ilocs": [0, 2, 5]}, index=[10, 20, 30]),
                [
                    {"start": 0, "end": 1, "label": 10},
                    {"start": 2, "end": 3, "label": 20},
                    {"start": 5, "end": 6, "label": 30},
                ],
            ),
        ],
    )
    def test_extract_segments_without_label(self, y, expected):
        """Use non-default index values as fallback labels in all formats."""
        assert RandIndex()._extract_segments(y, "y_true") == expected

    def test_extract_segments_mixed_dtypes(self):
        """Compare extracted numeric values without requiring their exact types."""
        y = pd.DataFrame({"start": [0, 2], "end": [2, 4], "label": [0.5, 1.5]})

        assert RandIndex()._extract_segments(y, "y_true") == [
            {"start": 0, "end": 2, "label": 0.5},
            {"start": 2, "end": 4, "label": 1.5},
        ]

    def test_extract_empty_dataframe(self):
        """Return an empty list for an empty DataFrame with valid columns."""
        y = pd.DataFrame(columns=["start", "end", "label"])

        assert RandIndex()._extract_segments(y, "y_true") == []

    def test_extract_invalid_dataframe(self):
        """Raise an informative error when no supported segment columns exist."""
        y = pd.DataFrame({"label": ["a"]})

        with pytest.raises(ValueError, match=r"Expected columns.*in y_true"):
            RandIndex()._extract_segments(y, "y_true")

    @pytest.mark.parametrize("use_loc", [True, False])
    def test_identical_segmentations_score_one(self, use_loc):
        """Score identical segmentations perfectly through the public API."""
        y = pd.DataFrame(
            {"ilocs": pd.IntervalIndex.from_breaks([0, 2, 4], closed="left")}
        )

        assert RandIndex(use_loc=use_loc)(y, y) == 1.0
