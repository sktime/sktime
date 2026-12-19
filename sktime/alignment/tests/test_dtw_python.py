"""Tests for the dtw-python alignment wrapper."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sktime.alignment.dtw_python import AlignerDTW
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(AlignerDTW),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "variable, column, window_size, expected_size",
    [(None, "a", None, 2), ("b", "b", 4, 4)],
)
def test_dtw_column_window_and_alignment(
    monkeypatch, variable, column, window_size, expected_size
):
    """Check the inputs to dtw-python and a non-identity path returned by it."""
    import dtw

    first = pd.DataFrame({"a": np.arange(20), "b": np.arange(20) + 10})
    second = pd.DataFrame({"a": np.arange(19) + 20, "b": np.arange(19) + 30})
    path = pd.DataFrame({"ind0": np.arange(20), "ind1": np.r_[0, np.arange(19)]})

    def fake_dtw(x, y, **kwargs):
        np.testing.assert_array_equal(x, first[column])
        np.testing.assert_array_equal(y, second[column])
        assert kwargs["window_type"] == "sakoechiba"
        assert kwargs["window_args"] == {"window_size": expected_size}
        return SimpleNamespace(
            index1=path.ind0.to_numpy(), index2=path.ind1.to_numpy(), distance=7.5
        )

    monkeypatch.setattr(dtw, "dtw", fake_dtw)
    aligner = AlignerDTW(
        variable_to_align=variable, window_type="sakoechiba", window_size=window_size
    )
    aligner.fit([first, second])

    pd.testing.assert_frame_equal(aligner.get_alignment(), path)
    assert aligner.get_distance() == 7.5
    np.testing.assert_array_equal(aligner.get_distance_matrix(), [[0, 7.5], [7.5, 0]])
