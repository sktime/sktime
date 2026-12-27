"""Test the ComposableTimeSeriesForestClassifier."""

__author__ = ["mloning"]

import numpy as np
import pandas as pd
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


@pytest.mark.skipif(
    not run_test_for_class(ComposableTimeSeriesForestClassifier),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tsf_bootstrap_oob_score():
    """Test composable TSF with bootstrap samples and out-of-bag score.

    Failure case of bug #11408, where fit failed with ``scikit-learn>=1.9``.
    """
    clf = ComposableTimeSeriesForestClassifier(
        n_estimators=5, bootstrap=True, oob_score=True, max_samples=0.8, random_state=0
    )
    clf.fit(X, y)

    assert 0 <= clf.oob_score_ <= 1
    assert clf.oob_decision_function_.shape == (X.shape[0], n_classes)

    proba = clf.predict_proba(X)
    assert proba.shape == (X.shape[0], n_classes)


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
    not run_test_for_class(ComposableTimeSeriesForestClassifier),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tsf_panel_conversion():
    """Keep NumPy panels 3D and preserve time labels on nested inputs (#10716)."""
    clf = ComposableTimeSeriesForestClassifier()
    values = np.arange(12).reshape(3, 1, 4)
    np.testing.assert_array_equal(clf._check_convert_X_for_predict(values), values)

    dates = pd.date_range("2020-01-01", periods=4)
    nested = pd.DataFrame(
        {"x": [pd.Series(row, index=dates) for row in values[:, 0]]},
        index=["b", "a", "c"],
    )
    panel = clf._check_convert_X_for_predict(nested)
    assert panel.index.equals(pd.MultiIndex.from_product([nested.index, dates]))
    np.testing.assert_array_equal(panel["x"], values.ravel())


@pytest.mark.skipif(
    not run_test_for_class(ComposableTimeSeriesForestClassifier),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tsf_panel_oob():
    """Bootstrap and compute out-of-bag predictions on whole series."""
    values = np.random.default_rng(42).normal(size=(12, 1, 10))
    labels = np.arange(12) % 2
    dates = pd.date_range("2020-01-01", periods=10)
    index = pd.MultiIndex.from_product([np.arange(10, 22), dates])
    panel = pd.DataFrame({"x": values.ravel()}, index=index)
    params = dict(
        n_estimators=10,
        bootstrap=True,
        oob_score=True,
        class_weight="balanced",
        max_samples=0.5,
        random_state=0,
    )
    from_array = ComposableTimeSeriesForestClassifier(**params).fit(values, labels)
    from_frame = ComposableTimeSeriesForestClassifier(**params).fit(panel, labels)

    # Each tree must train on six draws, even though the panel has 120 rows.
    for tree in from_frame.estimators_:
        assert tree.steps[-1][1].tree_.weighted_n_node_samples[0] == 6
    assert from_frame.feature_importances_.index.equals(dates)
    np.testing.assert_allclose(from_frame.oob_decision_function_.sum(axis=1), 1)
    np.testing.assert_allclose(
        from_frame.oob_decision_function_, from_array.oob_decision_function_
    )
    np.testing.assert_allclose(
        from_frame.predict_proba(panel), from_array.predict_proba(values)
    )

    # The panel has 120 rows but only 12 instances available to sample.
    with pytest.raises(ValueError, match="max_samples"):
        from_frame.set_params(max_samples=13).fit(panel, labels)


@pytest.mark.skipif(
    not run_test_for_class(ComposableTimeSeriesForestClassifier),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tsf_oob_empty_subset():
    """Trees drawing every series have no out-of-bag predictions to contribute."""
    values = np.random.default_rng(42).normal(size=(4, 1, 10))
    labels = np.array([0, 1, 0, 1])
    index = pd.MultiIndex.from_product([list("abcd"), range(10)])
    panel = pd.DataFrame({"x": values.ravel()}, index=index)
    params = dict(n_estimators=20, bootstrap=True, oob_score=True, random_state=1)
    from_array = ComposableTimeSeriesForestClassifier(**params).fit(values, labels)
    from_frame = ComposableTimeSeriesForestClassifier(**params).fit(panel, labels)
    np.testing.assert_allclose(from_frame.oob_decision_function_.sum(axis=1), 1)
    np.testing.assert_allclose(
        from_frame.oob_decision_function_, from_array.oob_decision_function_
    )


@pytest.mark.skipif(
    not run_test_for_class(ComposableTimeSeriesForestClassifier),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
class TestComposableForestSampling:
    """Regression tests for series-level sampling and custom pipeline inputs."""

    @pytest.mark.parametrize("max_samples", [0, -1, 0.0, -0.1, 1.5, np.nan])
    def test_invalid_sample_size(self, max_samples):
        """Invalid sample sizes must not be rounded to a usable draw count."""
        clf = ComposableTimeSeriesForestClassifier(
            n_estimators=1, bootstrap=True, max_samples=max_samples
        )
        with pytest.raises(ValueError, match="max_samples"):
            clf.fit(X, y)

    @pytest.mark.parametrize("max_samples", [True, "0.5"])
    def test_invalid_sample_type(self, max_samples):
        """Reject non-numeric sample sizes, including booleans."""
        clf = ComposableTimeSeriesForestClassifier(
            n_estimators=1, bootstrap=True, max_samples=max_samples
        )
        with pytest.raises(TypeError, match="max_samples"):
            clf.fit(X, y)

    @pytest.mark.parametrize("bootstrap", [False, True])
    def test_custom_pipeline(self, bootstrap):
        """Use the specified tree and preserve nested input at fit and predict."""

        def unpack(frame):
            return np.stack([series.to_numpy() for series in frame.iloc[:, 0]])

        panel = pd.DataFrame({"x": [pd.Series([i] * 5) for i in range(8)]})
        labels = np.arange(8) % 2
        estimator = Pipeline(
            [
                ("unpack", FunctionTransformer(unpack)),
                ("tree", DecisionTreeClassifier()),
            ]
        )
        clf = ComposableTimeSeriesForestClassifier(
            estimator=estimator, n_estimators=2, bootstrap=bootstrap, random_state=1
        )
        clf.fit(panel, labels)
        assert "unpack" in clf.estimators_[0].named_steps
        assert clf.predict_proba(panel).shape == (8, 2)

    def test_class_weight_without_bootstrap(self):
        """Balanced weights give equal probabilities for identical series."""
        panel = np.ones((8, 1, 10))
        labels = np.array([0] * 6 + [1] * 2)
        clf = ComposableTimeSeriesForestClassifier(
            n_estimators=1, class_weight="balanced", random_state=0
        ).fit(panel, labels)
        np.testing.assert_allclose(clf.predict_proba(panel), 0.5)

    def test_oob_score_uses_only_votes(self):
        """Training instances without predictions must not count as class zero."""
        panel = np.random.default_rng(1).normal(size=(12, 1, 10))
        labels = np.arange(12) % 2
        clf = ComposableTimeSeriesForestClassifier(
            n_estimators=1, bootstrap=True, oob_score=True, random_state=1
        ).fit(panel, labels)
        proba = clf.oob_decision_function_
        voted = np.isfinite(proba).all(axis=1)
        assert voted.any() and not voted.all()
        assert clf.oob_score_ == np.mean(proba[voted].argmax(axis=1) == labels[voted])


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
