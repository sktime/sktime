"""Test the ComposableTimeSeriesForestClassifier."""

__author__ = ["mloning"]

import numpy as np
import pytest
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

from sktime.classification.ensemble import (
    BaggingClassifier,
    ComposableTimeSeriesForestClassifier,
    WeightedEnsembleClassifier,
)
from sktime.datasets import load_unit_test
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.adapt import TabularToSeriesAdaptor
from sktime.transformations.compose import FeatureUnion
from sktime.transformations.segment import RandomIntervalSegmenter
from sktime.transformations.summarize import RandomIntervalFeatureExtractor
from sktime.utils._testing.panel import make_classification_problem
from sktime.utils.slope_and_trend import _slope

X, y = make_classification_problem()
n_classes = len(np.unique(y))

mean_transformer = TabularToSeriesAdaptor(
    FunctionTransformer(func=np.mean, validate=False, kw_args={"axis": 0})
)
std_transformer = TabularToSeriesAdaptor(
    FunctionTransformer(func=np.std, validate=False, kw_args={"axis": 0})
)


# Check simple cases.
@pytest.mark.skipif(
    not run_test_for_class(ComposableTimeSeriesForestClassifier),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tsf_predict_proba():
    """Test composable TSF predict proba."""
    clf = ComposableTimeSeriesForestClassifier(n_estimators=2)
    clf.fit(X, y)
    proba = clf.predict_proba(X)

    assert proba.shape == (X.shape[0], n_classes)
    np.testing.assert_array_equal(np.ones(X.shape[0]), np.sum(proba, axis=1))

    # test single row input
    y_proba = clf.predict_proba(X.iloc[[0], :])
    assert y_proba.shape == (1, n_classes)

    y_pred = clf.predict(X.iloc[[0], :])
    assert y_pred.shape == (1,)


# Compare results from different but equivalent implementations
# @pytest.mark.parametrize("n_intervals", ["log", 1, 3])
@pytest.mark.skipif(
    not run_test_for_class(ComposableTimeSeriesForestClassifier),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.xfail(reason="SeriesToPrimitivesTransformer will be deprecated, see 2179")
@pytest.mark.parametrize("n_intervals", [1])
@pytest.mark.parametrize("n_estimators", [1, 3])
def test_equivalent_model_specifications(n_intervals, n_estimators):
    """Test composable TSF vs an equivalent model."""
    random_state = 1234
    X_train, y_train = load_unit_test(split="train")
    X_test, y_test = load_unit_test(split="test")

    # Due to tie-breaking/floating point rounding in the final decision tree
    # classifier, the results depend on the
    # exact column order of the input data

    # Compare pipeline predictions outside of ensemble.
    steps = [
        (
            "segment",
            RandomIntervalSegmenter(n_intervals=n_intervals, random_state=random_state),
        ),
        (
            "transform",
            FeatureUnion([("mean", mean_transformer), ("std", std_transformer)]),
        ),
        ("clf", DecisionTreeClassifier(random_state=random_state, max_depth=2)),
    ]
    clf1 = Pipeline(steps)
    clf1.fit(X_train, y_train)
    a = clf1.predict(X_test)

    steps = [
        (
            "transform",
            RandomIntervalFeatureExtractor(
                n_intervals=n_intervals,
                features=[np.mean, np.std],
                random_state=random_state,
            ),
        ),
        ("clf", DecisionTreeClassifier(random_state=random_state, max_depth=2)),
    ]
    clf2 = Pipeline(steps)
    clf2.fit(X_train, y_train)
    b = clf2.predict(X_test)
    np.array_equal(a, b)


# Compare TimeSeriesForest ensemble predictions using pipeline as estimator
@pytest.mark.skipif(
    not run_test_for_class(ComposableTimeSeriesForestClassifier),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("n_intervals", ["sqrt", 1])
@pytest.mark.parametrize("n_estimators", [1, 3])
def test_tsf_predictions(n_estimators, n_intervals):
    """Test TSF predictions."""
    random_state = 1234
    X_train, y_train = load_unit_test(split="train")
    X_test, y_test = load_unit_test(split="test")

    features = [np.mean, np.std, _slope]
    steps = [
        (
            "transform",
            RandomIntervalFeatureExtractor(
                random_state=random_state, features=features
            ),
        ),
        ("clf", DecisionTreeClassifier(random_state=random_state, max_depth=2)),
    ]
    estimator = Pipeline(steps)

    clf1 = ComposableTimeSeriesForestClassifier(
        estimator=estimator, random_state=random_state, n_estimators=n_estimators
    )
    clf1.fit(X_train, y_train)
    a = clf1.predict_proba(X_test)

    # default, semi-modular implementation using
    # RandomIntervalFeatureExtractor internally
    clf2 = ComposableTimeSeriesForestClassifier(
        random_state=random_state, n_estimators=n_estimators
    )
    clf2.fit(X_train, y_train)
    b = clf2.predict_proba(X_test)

    np.testing.assert_array_equal(a, b)


@pytest.mark.skipif(
    not run_test_for_class(BaggingClassifier),
    reason="run test only if soft dependency present and increment test module",
)
def test_bagging_does_not_reseed_global_numpy_rng():
    """BaggingClassifier must not reseed the process-global numpy RNG, #11306.

    np.random.seed was called in _fit, so with the default random_state=None
    the global stream was reseeded from entropy (non-reproducible for other
    process users), and with an explicit seed the surrounding stream was
    reset instead of advanced.
    """
    import numpy as np

    from sktime.classification.dummy import DummyClassifier

    X = np.zeros((4, 1, 5))
    y = np.array([0, 1, 0, 1])

    for random_state in [None, 123]:
        np.random.seed(42)
        _ = np.random.rand()
        state_before = np.random.get_state()
        BaggingClassifier(DummyClassifier(), random_state=random_state).fit(X, y)
        state_after = np.random.get_state()

        def _states_equal(s1, s2):
            return all(
                np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
                for a, b in zip(s1, s2)
            )

        assert _states_equal(state_before, state_after), (
            "fit mutated the process-global numpy RNG state "
            f"(random_state={random_state!r})"
        )


@pytest.mark.skipif(
    not run_test_for_class(WeightedEnsembleClassifier),
    reason="run test only if soft dependency present and increment test module",
)
@pytest.mark.parametrize("label_dtype", [str, int])
@pytest.mark.parametrize("cv", [None, KFold(2)])
def test_weighted_ensemble_proba_metric_receives_probabilities(label_dtype, cv):
    """With metric_type="proba", the metric must receive float probabilities.

    Previously the probabilities were written into the array of predicted
    class labels, so they were cast to the label dtype, e.g., 0.6 became "0"
    for string labels or 0 for integer labels.
    """
    from sktime.classification.dummy import DummyClassifier

    X_train = np.arange(40).reshape(8, 1, 5)
    y_train = np.array([0, 0, 0, 1, 0, 0, 0, 1]).astype(label_dtype)

    received = []

    def metric(y_true, y_pred):
        received.append(np.asarray(y_pred))
        np.testing.assert_array_equal(y_true, y_train)
        return np.mean(y_pred)

    clf = WeightedEnsembleClassifier(
        [DummyClassifier(strategy="prior"), DummyClassifier(strategy="uniform")],
        weights=2,
        cv=cv,
        metric=metric,
        metric_type="proba",
    )
    clf.fit(X_train, y_train)

    expected = [np.full(8, 0.75), np.full(8, 0.5)]
    assert len(received) == len(expected)
    for y_pred, y_exp in zip(received, expected):
        assert np.issubdtype(y_pred.dtype, np.floating)
        np.testing.assert_allclose(y_pred, y_exp)
    np.testing.assert_allclose(list(clf.weights_.values()), [0.75**2, 0.5**2])
    expected_proba = np.average(
        [[0.75, 0.25], [0.5, 0.5]], axis=0, weights=[0.75**2, 0.5**2]
    )
    np.testing.assert_allclose(
        clf.predict_proba(X_train), np.tile(expected_proba, (8, 1))
    )


@pytest.mark.skipif(
    not run_test_for_class(WeightedEnsembleClassifier),
    reason="run test only if soft dependency present and increment test module",
)
@pytest.mark.parametrize("label_dtype", [str, int])
def test_weighted_ensemble_point_metric_receives_labels(label_dtype):
    """Point metrics still receive class labels when fitting ensemble weights."""
    from sktime.classification.dummy import DummyClassifier

    X_train = np.arange(40).reshape(8, 1, 5)
    y_train = np.array([0, 0, 0, 1, 0, 0, 0, 1]).astype(label_dtype)
    received = []

    def metric(y_true, y_pred):
        np.testing.assert_array_equal(y_true, y_train)
        received.append(y_pred)
        return np.mean(y_true == y_pred)

    clf = WeightedEnsembleClassifier(
        [DummyClassifier(strategy="prior")], weights=2, metric=metric
    ).fit(X_train, y_train)

    assert len(received) == 1
    np.testing.assert_array_equal(received[0], np.full(8, y_train[0]))
    np.testing.assert_allclose(list(clf.weights_.values()), [0.75**2])
