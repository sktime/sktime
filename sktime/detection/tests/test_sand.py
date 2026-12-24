"""Tests for the SAND streaming subsequence anomaly detector."""

__author__ = ["anupamkr1708"]

import numpy as np
import pandas as pd
import pytest

from sktime.detection.sand import (
    SAND,
    _align,
    _Model,
    _sbd,
    _shape,
    _update_clusters,
    _update_weights,
    _window_distances,
    _windows_to_points,
    _znormalize,
)
from sktime.tests.test_switch import run_test_for_class

pytestmark = pytest.mark.skipif(
    not run_test_for_class(SAND),
    reason="run test only if softdeps are present and incrementally (if requested)",
)

PERIOD = 20


def _make_series(n_timepoints=600, anomalies=(), seed=0):
    """Noisy sine, with a fast square wave of one period inserted at ``anomalies``."""
    rng = np.random.RandomState(seed)
    values = np.sin(2 * np.pi * np.arange(n_timepoints) / PERIOD)
    values += 0.03 * rng.randn(n_timepoints)
    for start in anomalies:
        values[start : start + PERIOD] = np.where(np.arange(PERIOD) % 6 < 3, 1, -1)
    return pd.Series(values)


def _make_detector(**kwargs):
    params = {
        "window_length": PERIOD,
        "n_clusters": 3,
        "batch_size": 200,
        "random_state": 0,
    }
    params.update(kwargs)
    return SAND(**params)


def _naive_znormalize(w):
    return np.zeros(len(w)) if np.all(w == w[0]) else (w - w.mean()) / w.std()


def _naive_sbd(a, b):
    """Shape-based distance by explicit loop over all shifts."""
    n = len(a)
    best = max(
        sum(a[i + s] * b[i] for i in range(n) if 0 <= i + s < n)
        for s in range(-n + 1, n)
    )
    return 1 - best / (np.linalg.norm(a) * np.linalg.norm(b))


def _naive_window_distances(x, centroids, weights, window_length):
    """Eq. 5 of the paper by explicit loops."""
    distances = []
    for i in range(len(x) - window_length + 1):
        query = _naive_znormalize(x[i : i + window_length])
        total = 0.0
        for centroid, weight in zip(centroids, weights):
            total += weight * min(
                np.linalg.norm(
                    query - _naive_znormalize(centroid[j : j + window_length])
                )
                for j in range(len(centroid) - window_length + 1)
            )
        distances.append(total)
    return np.array(distances)


def _assert_same_model(first, second):
    for name in _Model._fields:
        left, right = getattr(first, name), getattr(second, name)
        if name == "scatter":
            assert len(left) == len(right)
            left, right = np.array(left), np.array(right)
        np.testing.assert_array_equal(left, right, err_msg=name)


def test_znormalize():
    """Hand values, constant rows, and scale and offset invariance."""
    expected = np.array([-1.0, 0.0, 1.0]) * np.sqrt(1.5)
    np.testing.assert_allclose(_znormalize(np.array([1.0, 2.0, 3.0])), expected)

    for scale, offset in [(1e-200, 0), (1e150, 0), (1e-3, 1e9), (5.0, -100.0)]:
        row = scale * np.array([1.0, 2.0, 3.0]) + offset
        np.testing.assert_allclose(_znormalize(row), expected, rtol=1e-3)

    constant = np.array([np.full(7, 0.1), np.full(7, -3e12), np.zeros(7)])
    np.testing.assert_array_equal(_znormalize(constant), np.zeros((3, 7)))


def test_znormalize_extreme_values():
    """Values near the float limit do not overflow, each row is scaled on its own."""
    rows = np.array(
        [
            [1e308, 1.1e308, 1.2e308],
            [-1.2e308, -1.1e308, -1e308],
            [-1.7e308, 0.0, 1.7e308],
            [1e308, 1e308, 1e308],
            [-1e308, -1e308, -1e308],
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 4.0],
        ]
    )
    # the same shapes in units that can be normalised directly
    small = np.array(
        [
            [10, 11, 12],
            [-12, -11, -10],
            [-17, 0, 17],
            [1, 1, 1],
            [-1, -1, -1],
            [0, 0, 0],
            [1, 2, 4],
        ]
    )
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = _znormalize(rows)

    expected = [_naive_znormalize(row) for row in small]
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_fit_and_score_near_the_float_limit():
    """The public methods handle finite values whose sum or range overflows."""
    X = pd.Series([1e308, 1.1e308, 1.2e308])
    detector = SAND(
        window_length=2, centroid_length=3, n_clusters=1, batch_size=3, random_state=0
    )
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        scores = detector.fit(X).transform_scores(X)

    ramp = np.array([-1.0, 0.0, 1.0]) * np.sqrt(1.5)
    np.testing.assert_allclose(detector.model_.centroids, [ramp], atol=1e-12)
    # all windows of length 2 have the same shape as part of the centroid
    np.testing.assert_allclose(scores["scores"], 0, atol=1e-12)


def test_sbd_and_alignment():
    """Distances against an explicit loop, and the shift convention."""
    rng = np.random.RandomState(0)
    rows = _znormalize(rng.randn(8, 9))
    distances, _ = _sbd(rows[:3], rows)
    expected = [[_naive_sbd(reference, row) for row in rows] for reference in rows[:3]]
    np.testing.assert_allclose(distances, expected, atol=1e-12)

    # the second sequence is the first one delayed by one step
    reference = np.array([[1.0, -1.0, 0.0]])
    delayed = np.array([[0.0, 1.0, -1.0]])
    distance, shift = _sbd(reference, delayed)
    np.testing.assert_allclose(distance, [[0.0]], atol=1e-12)
    np.testing.assert_array_equal(shift, [[-1]])
    np.testing.assert_array_equal(_align(delayed, shift[0]), reference)


def test_sbd_of_constant_sequences():
    """Two flat sequences are identical, a flat and a non-flat one are not."""
    rows = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, -1.0]])
    np.testing.assert_allclose(
        _sbd(rows, rows)[0], [[0.0, 1.0], [1.0, 0.0]], atol=1e-12
    )


def test_shape_extraction():
    """The shape of identical members is that member, including its sign."""
    member = _znormalize(np.array([0.0, 1.0, 4.0, 1.0, 0.0, -2.0]))
    for sign in [1, -1]:
        members = np.tile(sign * member, (4, 1))
        np.testing.assert_allclose(_shape(members.T @ members, members), sign * member)

    flat = np.zeros((3, 6))
    np.testing.assert_array_equal(_shape(flat.T @ flat, flat), np.zeros(6))


def test_cluster_creation_and_merge():
    """Scatter, size, threshold and last position, Eq. 3 and Algorithm 3."""
    up = _znormalize(np.array([0.0, 1.0, 2.0, 3.0, 4.0]))
    spike = _znormalize(np.array([0.0, 0.0, 5.0, 0.0, 0.0]))
    noisy = _znormalize(np.array([0.0, 1.1, 1.9, 3.0, 4.2]))

    model = _Model.empty(5, seed=0)
    model = _update_clusters(
        model, np.array([up, noisy]), np.array([0, 0]), np.array([up]), 10
    )
    assert model.sizes.tolist() == [2]
    assert model.last_seen.tolist() == [1]
    tau = (0 + _naive_sbd(up, noisy)) / 2
    np.testing.assert_allclose(model.thresholds, [tau])

    # an identical shape is merged, a different shape becomes a new cluster
    model = _update_clusters(
        model, np.array([up, spike]), np.array([0, 1]), np.array([up, spike]), 10
    )
    assert model.sizes.tolist() == [3, 1]
    assert model.last_seen.tolist() == [10, 11]
    np.testing.assert_allclose(model.thresholds, [2 * tau / 3, 0], atol=1e-12)
    assert model.n_seen == 20
    np.testing.assert_allclose(model.distances[0, 1], model.distances[1, 0])

    # the merged scatter matrix is the sum over all members, no alignment shift needed
    expected = 2 * np.outer(up, up) + np.outer(noisy, noisy)
    np.testing.assert_allclose(model.scatter[0], expected, atol=1e-12)
    np.testing.assert_allclose(model.scatter[1], np.outer(spike, spike))


def test_merge_picks_the_nearest_cluster_within_its_threshold():
    """A farther cluster is used if the nearest one does not qualify."""
    up = _znormalize(np.array([0.0, 1.0, 2.0, 3.0, 4.0]))
    spike = _znormalize(np.array([0.0, 0.0, 5.0, 0.0, 0.0]))
    noisy = _znormalize(np.array([0.0, 1.1, 1.9, 3.0, 4.2]))

    model = _update_clusters(
        _Model.empty(5, seed=0),
        np.array([up, spike]),
        np.array([0, 1]),
        np.array([up, spike]),
        10,
    )
    model = model._replace(thresholds=np.array([0.0, 2.0]))
    model = _update_clusters(
        model, np.array([noisy]), np.array([0]), np.array([noisy]), 10
    )
    assert model.sizes.tolist() == [1, 2]


def test_only_windows_inside_a_batch_are_clustered():
    """Each batch contributes batch_size - centroid_length + 1 subsequences."""
    detector = _make_detector().fit(_make_series(600))
    assert detector.model_.sizes.sum() == 3 * (200 - 3 * PERIOD + 1)


def test_weights_with_time_decay():
    """Hand computed example of Eq. 2 and Eq. 4."""
    model = _Model.empty(5, seed=0)._replace(
        sizes=np.array([2, 4]),
        distances=np.array([[0.0, 0.5], [0.5, 0.0]]),
        last_seen=np.array([6, 19]),
        n_seen=20,
    )
    # first batch: 2^2 / 0.5 and 4^2 / 0.5, normalised
    first = _update_weights(model, alpha=0.5, batch_length=10)
    np.testing.assert_allclose(first.weights, [0.2, 0.8])

    # cluster 0 was last seen 14 points ago, its decay is 14 - 10 = 4
    second = _update_weights(
        model._replace(weights=np.array([0.5, 0.5])), alpha=0.5, batch_length=10
    )
    expected = np.array([0.25 + 0.5 * 0.2 / 4, 0.25 + 0.5 * 0.8])
    np.testing.assert_allclose(second.weights, expected / expected.sum())


def test_window_distances_and_score_statistics():
    """Eq. 5 and Eq. 6 against an explicit loop implementation."""
    X = _make_series(160, seed=3)
    x = X.to_numpy()
    detector = SAND(
        window_length=6, n_clusters=2, batch_size=80, alpha=0.25, random_state=0
    )
    detector.fit(X.iloc[:80])
    first = detector.model_
    d_first = _naive_window_distances(x[:80], first.centroids, first.weights, 6)
    np.testing.assert_allclose([first.mean, first.std], [d_first.mean(), d_first.std()])

    detector.update(X.iloc[80:])
    second = detector.model_
    d_second = _naive_window_distances(x[80:], second.centroids, second.weights, 6)
    np.testing.assert_allclose(
        _window_distances(x[80:], second, 6), d_second, atol=1e-10
    )
    np.testing.assert_allclose(second.mean, 0.25 * d_second.mean() + 0.75 * first.mean)
    np.testing.assert_allclose(second.std, 0.25 * d_second.std() + 0.75 * first.std)

    scores = detector.transform_scores(X.iloc[80:])["scores"].to_numpy()
    standardised = (d_second - second.mean) / second.std
    covering = [standardised[max(0, p - 5) : p + 1].mean() for p in range(80)]
    np.testing.assert_allclose(scores, covering, atol=1e-10)


@pytest.mark.parametrize(
    "window_scores, window_length, expected",
    [
        ([1.0, 2.0, 3.0], 3, [1.0, 1.5, 2.0, 2.5, 3.0]),
        ([4.0], 3, [4.0, 4.0, 4.0]),
        ([1.0, 3.0, 5.0, 7.0], 2, [1.0, 2.0, 4.0, 6.0, 7.0]),
    ],
)
def test_windows_to_points(window_scores, window_length, expected):
    """Each point gets the mean of the windows that contain it."""
    result = _windows_to_points(np.array(window_scores), window_length)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("start", [0, 300, 580])
def test_detects_inserted_subsequence(start):
    """An inserted shape scores highest, also at the start and end of the series."""
    X = _make_series(600, anomalies=[start])
    detector = _make_detector(batch_size=600).fit(X)
    scores = detector.transform_scores(X)["scores"]

    assert start - PERIOD < scores.idxmax() < start + PERIOD
    ilocs = detector.predict(X)["ilocs"].to_numpy()
    assert len(ilocs) > 0
    assert np.all((ilocs > start - PERIOD) & (ilocs < start + 2 * PERIOD))


@pytest.mark.parametrize("start", [390, 460])
def test_online_detection_after_and_across_batches(start):
    """``update_predict`` flags an anomaly in a new batch.

    The anomaly starting at 390 straddles the boundary between two batches.
    """
    X = _make_series(600, anomalies=[start])
    detector = _make_detector().fit(X.iloc[:200])

    detected = []
    for offset in [200, 400]:
        ilocs = detector.update_predict(X.iloc[offset : offset + 200])["ilocs"]
        detected.extend(ilocs + offset)

    assert set(range(start + 5, start + 15)) & set(detected)
    assert all(start - PERIOD < i < start + 2 * PERIOD for i in detected)


@pytest.mark.parametrize("chunk_size", [1, 7, 199, 200, 201, 450])
def test_model_does_not_depend_on_update_chunks(chunk_size):
    """Cutting the stream differently gives the identical model."""
    X = _make_series(900, anomalies=[500])
    reference = _make_detector().fit(X)

    detector = _make_detector().fit(X.iloc[:200])
    for start in range(200, len(X), chunk_size):
        detector.update(X.iloc[start : start + chunk_size])

    _assert_same_model(detector.model_, reference.model_)
    pd.testing.assert_frame_equal(
        detector.transform_scores(X), reference.transform_scores(X)
    )


def test_incomplete_batch_is_buffered():
    """The model changes only once a full batch is available."""
    X = _make_series(400)
    detector = _make_detector().fit(X.iloc[:200])
    model = detector.model_

    detector.update(X.iloc[200:399])
    assert detector.model_ is model

    detector.update(X.iloc[399:])
    assert detector.model_.n_batches == 2
    assert detector.model_.n_seen == 400


def test_scoring_does_not_change_the_model():
    """All scoring methods are pure."""
    X = _make_series(600, anomalies=[500])
    detector = _make_detector().fit(X.iloc[:450])
    model, buffer = detector.model_, detector._buffer.copy()
    first = detector.transform_scores(X)

    detector.predict(X)
    detector.predict_points(X)
    detector.predict_scores(X)

    assert detector.model_ is model
    np.testing.assert_array_equal(detector._buffer, buffer)
    pd.testing.assert_frame_equal(detector.transform_scores(X), first)


def test_update_predict_equals_update_then_predict():
    """``update_predict`` keeps the order of the base class."""
    X = _make_series(600, anomalies=[500])
    first = _make_detector().fit(X.iloc[:400])
    second = _make_detector().fit(X.iloc[:400])

    expected = first.update(X.iloc[400:]).predict(X.iloc[400:])
    pd.testing.assert_frame_equal(second.update_predict(X.iloc[400:]), expected)


def test_output_formats_and_index():
    """Dense scores keep the index, events are positional."""
    X = _make_series(600, anomalies=[300])
    X.index = pd.date_range("2020-01-01", periods=600, freq="h")
    detector = _make_detector(batch_size=600).fit(X)

    scores = detector.transform_scores(X)
    assert list(scores.columns) == ["scores"]
    assert scores.index.equals(X.index)

    ilocs = detector.predict(X)["ilocs"]
    assert ilocs.dtype == "int64"
    np.testing.assert_array_equal(ilocs, np.flatnonzero(scores["scores"] > 3))
    np.testing.assert_array_equal(
        detector.predict_scores(X)["scores"], scores["scores"].iloc[ilocs]
    )
    assert detector.transform(X)["labels"].sum() == len(ilocs)


@pytest.mark.parametrize("to_input", [np.asarray, pd.DataFrame])
def test_input_types(to_input):
    """Arrays and one-column frames give the same result as a series."""
    X = _make_series(600, anomalies=[300])
    expected = _make_detector().fit(X).predict_points(X)
    other = to_input(X)

    detector = _make_detector().fit(other)
    pd.testing.assert_frame_equal(detector.predict_points(other), expected)
    pd.testing.assert_frame_equal(detector.predict(other), expected)


@pytest.mark.parametrize("value", [0.0, 3.7, 1e9 + 0.1])
def test_constant_series(value):
    """Constant data gives one cluster, finite scores and no anomaly."""
    X = pd.Series(np.full(600, value))
    detector = _make_detector().fit(X)

    assert detector.n_clusters_ == 1
    np.testing.assert_array_equal(detector.transform_scores(X)["scores"], 0)
    assert len(detector.predict(X)) == 0


def test_exactly_periodic_series_has_no_anomaly():
    """Rounding noise in a perfectly periodic series is not amplified."""
    X = pd.Series(np.sin(2 * np.pi * (np.arange(1500) % PERIOD) / PERIOD))
    detector = _make_detector(batch_size=500).fit(X)

    assert np.abs(detector.transform_scores(X)["scores"]).max() < 1e-6
    assert len(detector.predict(X)) == 0


@pytest.mark.parametrize("scale, offset", [(1e-9, 0.0), (1e9, 0.0), (10.0, -1e4)])
def test_scale_and_offset_invariance(scale, offset):
    """Scores do not depend on the unit or the level of the series."""
    X = _make_series(600, anomalies=[300])
    scores = _make_detector().fit(X).transform_scores(X)
    Y = scale * X + offset
    other = _make_detector().fit(Y).transform_scores(Y)
    np.testing.assert_allclose(other["scores"], scores["scores"], atol=1e-5)


def test_short_input_to_scoring():
    """Too short input cannot be scored, but still updates the model."""
    X = _make_series(401)
    detector = _make_detector().fit(X.iloc[:400])

    with pytest.warns(UserWarning, match="fewer than window_length"):
        assert len(detector.update_predict(X.iloc[400:])) == 0
    assert len(detector._buffer) == 1

    with pytest.warns(UserWarning, match="fewer than window_length"):
        scores = detector.transform_scores(X.iloc[: PERIOD - 1])
    assert scores["scores"].isna().all()


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_invalid_values_leave_the_model_unchanged(bad_value):
    """Missing and infinite values raise before any state changes."""
    X = _make_series(600)
    detector = _make_detector().fit(X.iloc[:300])
    model, buffer = detector.model_, detector._buffer.copy()

    X_bad = X.iloc[300:].copy()
    X_bad.iloc[-1] = bad_value
    for method in [detector.update, detector.update_predict, detector.predict]:
        with pytest.raises(ValueError, match="missing or infinite"):
            method(X_bad)

    assert detector.model_ is model
    np.testing.assert_array_equal(detector._buffer, buffer)


def test_empty_update_and_input_is_not_retained():
    """An empty update does nothing, and buffered data is a copy."""
    values = _make_series(350).to_numpy()
    detector = _make_detector().fit(values)
    buffer = detector._buffer.copy()

    detector.update(values[:0])

    np.testing.assert_array_equal(detector._buffer, buffer)
    assert not np.shares_memory(detector._buffer, values)
    assert detector._buffer.base is None  # a view would keep the whole input alive
    assert not hasattr(detector, "_X")


def test_refit_and_clone_are_reproducible():
    """Fitting again discards the stream seen before."""
    X = _make_series(600)
    detector = _make_detector().fit(X)
    model = detector.model_

    detector.fit(_make_series(600, seed=1)).fit(X)
    _assert_same_model(detector.model_, model)
    _assert_same_model(detector.clone().fit(X).model_, model)


@pytest.mark.parametrize(
    "params",
    [
        {"window_length": 1},
        {"window_length": 2.5},
        {"centroid_length": PERIOD},
        {"n_clusters": 0},
        {"batch_size": 3 * PERIOD + 1},
        {"alpha": -0.1},
        {"alpha": 1.1},
        {"threshold": np.nan},
    ],
)
def test_invalid_parameters(params):
    """Invalid hyper-parameters raise in ``fit``."""
    name = next(iter(params))
    with pytest.raises(ValueError, match=name):
        _make_detector(**params).fit(_make_series())


def test_insufficient_training_data():
    """Fit needs enough points for one window per cluster."""
    detector = _make_detector()
    with pytest.raises(ValueError, match="at least"):
        detector.fit(_make_series(3 * PERIOD + 1))
    assert not detector.is_fitted

    detector.fit(_make_series(3 * PERIOD + 2))
    assert detector.n_clusters_ >= 1
