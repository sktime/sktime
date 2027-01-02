# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
# Ported from skchange (BSD-3-Clause), original authors: Tveten
"""Tests for the CircularBinarySegmentation detector."""

import numpy as np
import pandas as pd
import pytest

from sktime.detection._change_scores._from_cost import ChangeScore
from sktime.detection.circular_binseg import CircularBinarySegmentation
from sktime.detection.costs import L2Cost
from sktime.tests.test_switch import run_test_module_changed


def _make_anomaly_data(
    n=100, p=1, anomaly_start=30, anomaly_end=50, shift=20.0, seed=42
):
    """Generate test data with a known anomaly segment."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.standard_normal((n, p)))
    X.iloc[anomaly_start:anomaly_end] += shift
    return X


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_cbs_invalid_score_string():
    """Test CBS rejects a string as anomaly_score."""
    with pytest.raises(ValueError, match="anomaly_score"):
        CircularBinarySegmentation("l2")


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_cbs_invalid_score_change_score():
    """Test CBS rejects a ChangeScore as anomaly_score."""
    with pytest.raises(ValueError, match="anomaly_score"):
        CircularBinarySegmentation(ChangeScore(L2Cost()))


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_cbs_detects_anomaly():
    """Test CBS detects a clear segment anomaly."""
    X = _make_anomaly_data(n=100, anomaly_start=30, anomaly_end=50, shift=20.0)
    detector = CircularBinarySegmentation(penalty=20.0, min_segment_length=3)
    anomalies = detector.fit_predict(X)["ilocs"]

    assert len(anomalies) >= 1
    assert hasattr(anomalies.iloc[0], "left")
    found = any(a.left <= 40 < a.right for a in anomalies)
    assert found


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_cbs_multiple_anomalies():
    """Test CBS detects multiple non-overlapping anomalies."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.standard_normal((100, 1)))
    X.iloc[20:30] += 15.0
    X.iloc[60:70] += 15.0

    detector = CircularBinarySegmentation(penalty=15.0, min_segment_length=3)
    anomalies = detector.fit_predict(X)["ilocs"]

    assert len(anomalies) >= 1
    assert all(hasattr(a, "left") for a in anomalies)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_cbs_empty_result():
    """Test CBS with very high penalty produces no anomalies."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.standard_normal((100, 1)))
    detector = CircularBinarySegmentation(penalty=1e6)
    result = detector.fit_predict(X)
    assert "ilocs" in result.columns
    assert len(result) == 0


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize("param", [None, 0.5, np.array([0.2, -0.3])])
def test_local_anomaly_score_l2_matches_reference(param):
    """Test vectorized LocalAnomalyScore(L2Cost) matches scalar fallback."""
    from sktime.detection._anomaly_scores._from_cost import LocalAnomalyScore
    from sktime.detection.costs import L2Cost

    class _L2Subclass(L2Cost):
        pass

    rng = np.random.default_rng(7)
    X = rng.standard_normal((35, 2))
    cuts = np.array(
        [
            [0, 3, 10, 15],
            [2, 5, 18, 25],
            [4, 8, 12, 35],
            [10, 11, 29, 30],
        ],
        dtype=np.int64,
    )

    fast = LocalAnomalyScore(L2Cost(param=param))
    ref = LocalAnomalyScore(_L2Subclass(param=param))
    np.testing.assert_allclose(
        fast.evaluate(X, cuts), ref.evaluate(X, cuts), rtol=1e-12, atol=1e-12
    )

    empty_cuts = np.empty((0, 4), dtype=np.int64)
    empty_res = fast.evaluate(X, empty_cuts)
    assert empty_res.shape == (0, X.shape[1])


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize(
    "start,end,min_seg",
    [
        (0, 2, 1),
        (0, 3, 1),
        (3, 9, 2),
        (5, 20, 3),
        (0, 12, 4),
    ],
)
def test_make_anomaly_intervals_matches_loop(start, end, min_seg):
    """Test vectorized _make_anomaly_intervals matches explicit nested loop."""
    from sktime.detection.circular_binseg import _make_anomaly_intervals

    starts_ref, ends_ref = [], []
    for i in range(start + min_seg, end - min_seg + 2):
        for j in range(i + min_seg, end - min_seg + 1):
            if end - j + i - start >= min_seg:
                starts_ref.append(i)
                ends_ref.append(j)

    starts, ends = _make_anomaly_intervals(start, end, min_seg)
    np.testing.assert_array_equal(starts, np.array(starts_ref, dtype=np.int64))
    np.testing.assert_array_equal(ends, np.array(ends_ref, dtype=np.int64))


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_cbs_matches_fallback_and_handles_short_series():
    """Test batched CBS matches fallback scorer and handles short series."""
    from sktime.detection._anomaly_scores._from_cost import LocalAnomalyScore
    from sktime.detection.costs import L2Cost

    class _L2Subclass(L2Cost):
        pass

    rng = np.random.default_rng(123)
    X = rng.standard_normal((20, 2))
    X[6:10, :] += 4.0
    df = pd.DataFrame(X)

    fast_res = CircularBinarySegmentation(min_segment_length=2).fit_predict(df)
    ref_res = CircularBinarySegmentation(
        anomaly_score=LocalAnomalyScore(_L2Subclass()), min_segment_length=2
    ).fit_predict(df)
    pd.testing.assert_frame_equal(fast_res, ref_res)

    short_df = pd.DataFrame(rng.standard_normal((5, 2)))
    short_res = CircularBinarySegmentation(min_segment_length=3).fit_predict(short_df)
    assert len(short_res) == 0


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_local_anomaly_score_l2_large_constant_offset():
    """Test LocalAnomalyScore(L2Cost) stays zero on large constant offsets."""
    from sktime.detection._anomaly_scores._from_cost import LocalAnomalyScore
    from sktime.detection.costs import L2Cost

    X = np.full((14, 1), 100000002.0)
    cuts = np.array([[0, 2, 7, 14]], dtype=np.int64)
    scores = LocalAnomalyScore(L2Cost()).evaluate(X, cuts)
    np.testing.assert_allclose(scores, np.zeros((1, 1)), atol=1e-12)

    detector = CircularBinarySegmentation(penalty=20.0, min_segment_length=1)
    assert len(detector.fit_predict(pd.DataFrame(X))) == 0


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_local_anomaly_score_l2_remote_large_values():
    """Test remote large values do not corrupt local mean-contrast scores."""
    from sktime.detection._anomaly_scores._from_cost import LocalAnomalyScore
    from sktime.detection.costs import L2Cost

    class _L2Subclass(L2Cost):
        pass

    X = np.array([0, 0, 10, 10, 0, 0] + [1e10] * 6, dtype=float).reshape(-1, 1)
    cuts = np.array([[0, 2, 4, 6]], dtype=np.int64)
    fast_scores = LocalAnomalyScore(L2Cost()).evaluate(X, cuts)
    ref_scores = LocalAnomalyScore(_L2Subclass()).evaluate(X, cuts)
    np.testing.assert_allclose(fast_scores, np.array([[400.0 / 3.0]]), atol=1e-12)
    np.testing.assert_allclose(fast_scores, ref_scores, rtol=1e-12, atol=1e-12)

    df = pd.DataFrame(X)
    fast_cbs = CircularBinarySegmentation(
        min_segment_length=2, penalty=200.0
    ).fit_predict(df)
    ref_cbs = CircularBinarySegmentation(
        anomaly_score=LocalAnomalyScore(_L2Subclass()),
        min_segment_length=2,
        penalty=200.0,
    ).fit_predict(df)
    pd.testing.assert_frame_equal(fast_cbs, ref_cbs)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_local_anomaly_score_l2_extreme_scale_and_int32_cuts():
    """Test L2 fast path avoids inf overflow and int32 length wraparound."""
    from sktime.detection._anomaly_scores._from_cost import LocalAnomalyScore
    from sktime.detection.costs import L2Cost

    scorer = LocalAnomalyScore(L2Cost())

    X_extreme = np.array([[-4.5e153], [9e153], [-4.5e153]])
    extreme_score = scorer.evaluate(X_extreme, np.array([[0, 1, 2, 3]], dtype=np.int64))
    assert np.isfinite(extreme_score).all()
    np.testing.assert_allclose(extreme_score, np.array([[1.215e308]]), rtol=1e-12)

    X_long = np.zeros((100_000, 1))
    X_long[25_000:75_000] = 1.0
    cuts_i32 = np.array([[0, 25_000, 75_000, 100_000]], dtype=np.int32)
    cuts_i64 = cuts_i32.astype(np.int64)
    score_i32 = scorer.evaluate(X_long, cuts_i32)
    score_i64 = scorer.evaluate(X_long, cuts_i64)
    np.testing.assert_allclose(score_i32, np.array([[25_000.0]]), rtol=1e-12)
    np.testing.assert_allclose(score_i32, score_i64, rtol=1e-12)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize("batch_size", [3, 7])
def test_cbs_bounded_batch_matches_single_batch(batch_size):
    """Test bounded batch reduction preserves ties, negative scores, and results."""
    from sktime.detection._anomaly_scores._from_cost import LocalAnomalyScore
    from sktime.detection._compose import PenalisedScore
    from sktime.detection.circular_binseg import _run_circular_binseg
    from sktime.detection.costs import L2Cost

    rng = np.random.default_rng(99)
    X_anom = rng.standard_normal((22, 2))
    X_anom[7:12, :] += 4.0
    X_const = np.zeros((16, 1))

    for X, min_seg, penalty in [(X_anom, 2, 20.0), (X_const, 1, 50.0)]:
        scorer = PenalisedScore(LocalAnomalyScore(L2Cost()), penalty=penalty)
        ref = _run_circular_binseg(scorer, X, min_seg, 1000, 1.5, batch_size=100_000)
        batched = _run_circular_binseg(
            scorer, X, min_seg, 1000, 1.5, batch_size=batch_size
        )
        assert batched[0] == ref[0]
        np.testing.assert_allclose(batched[1], ref[1], rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(batched[2], ref[2])
        np.testing.assert_array_equal(batched[3], ref[3])
