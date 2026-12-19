"""Test the ComposableTimeSeriesForestClassifier."""

__author__ = ["mloning"]

import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

from sktime.classification.ensemble import (
    BaggingClassifier,
    ComposableTimeSeriesForestClassifier,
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
    not run_test_for_class(ComposableTimeSeriesForestClassifier),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tsf_bootstrap_proba_aligns_missing_classes():
    """Bootstrap trees may omit classes; predict_proba stays forest-aligned."""
    X_local, y_local = make_classification_problem(
        n_instances=12, n_classes=3, n_timepoints=10, random_state=0
    )
    clf = ComposableTimeSeriesForestClassifier(
        n_estimators=8,
        bootstrap=True,
        max_samples=1,
        oob_score=True,
        random_state=0,
    )
    clf.fit(X_local, y_local)
    proba = clf.predict_proba(X_local)
    assert proba.shape == (X_local.shape[0], 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert clf.oob_decision_function_.shape == (X_local.shape[0], 3)


@pytest.mark.skipif(
    not run_test_for_class(ComposableTimeSeriesForestClassifier),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "labels",
    [
        np.array([10, 20]),
        np.array(["neg", "pos"]),
    ],
)
def test_tsf_proba_aligns_encoded_noncontiguous_labels(labels):
    """Trees see encoded 0..k-1 targets; proba columns follow original labels."""
    X_local, y_local = make_classification_problem(
        n_instances=16, n_classes=2, n_timepoints=10, random_state=0
    )
    y_mapped = np.where(y_local == 0, labels[0], labels[1])
    clf = ComposableTimeSeriesForestClassifier(
        n_estimators=6,
        bootstrap=True,
        oob_score=True,
        random_state=0,
    )
    clf.fit(X_local, y_mapped)
    proba = clf.predict_proba(X_local)
    assert list(clf.classes_) == list(labels)
    assert proba.shape == (X_local.shape[0], 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert np.all(proba.sum(axis=1) > 0)
    y_pred = clf.predict(X_local)
    assert set(np.unique(y_pred)).issubset(set(labels.tolist()))
    assert clf.oob_decision_function_.shape == (X_local.shape[0], 2)
    assert np.isfinite(clf.oob_score_)


@pytest.mark.skipif(
    not run_test_for_class(ComposableTimeSeriesForestClassifier),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tsf_warm_start_keeps_per_tree_bootstrap_weights():
    """Warm-start refits keep each retained tree's original bootstrap weight.

    Public ``fit`` resets fitted state, so this exercises the forest ``_fit``
    path that retains trees when ``warm_start=True``.
    """
    from sktime.datatypes import convert_to

    X_local, y_local = make_classification_problem(
        n_instances=16, n_classes=2, n_timepoints=10, random_state=0
    )
    clf = ComposableTimeSeriesForestClassifier(
        n_estimators=4,
        bootstrap=True,
        oob_score=True,
        warm_start=True,
        class_weight={0: 1, 1: 3},
        random_state=0,
    )
    clf.fit(X_local, y_local)
    first_weights = [
        None if w is None else w.copy() for w in clf._bootstrap_sample_weights
    ]
    retained = list(clf.estimators_)
    assert len(first_weights) == 4

    clf.set_params(n_estimators=6, class_weight={0: 1, 1: 9})
    clf.estimators_ = retained
    clf._bootstrap_sample_weights = first_weights
    X_inner = convert_to(X_local, "nested_univ")
    clf._fit(X_inner, y_local)
    assert len(clf.estimators_) == 6
    assert len(clf._bootstrap_sample_weights) == 6
    for old, kept in zip(first_weights, clf._bootstrap_sample_weights[:4]):
        np.testing.assert_array_equal(old, kept)
    assert not np.array_equal(
        clf._bootstrap_sample_weights[0], clf._bootstrap_sample_weights[-1]
    )
    assert np.isfinite(clf.oob_score_)
