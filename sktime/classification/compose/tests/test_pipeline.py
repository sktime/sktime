# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Unit tests for (dunder) composition functionality attached to the base class."""

__author__ = ["fkiraly"]
__all__ = []
import pytest
from sklearn.preprocessing import StandardScaler

from sktime.classification.compose import ClassifierPipeline
from sktime.classification.distance_based import KNeighborsTimeSeriesClassifier
from sktime.tests.test_switch import run_test_module_changed
from sktime.utils._testing.estimator_checks import _assert_array_almost_equal
from sktime.utils._testing.panel import _make_classification_y, _make_panel_X


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.classification", "sktime.dists_kernels"]),
    reason="run test only if classification or distances code has changed",
)
def test_dunder_mul():
    """Test the mul dunder method."""
    RAND_SEED = 42
    y = _make_classification_y(n_instances=10, random_state=RAND_SEED)
    X = _make_panel_X(n_instances=10, n_timepoints=20, random_state=RAND_SEED, y=y)
    X_test = _make_panel_X(n_instances=5, n_timepoints=20, random_state=RAND_SEED)

    from sktime.transformations.exponent import ExponentTransformer

    t1 = ExponentTransformer(power=4)
    t2 = ExponentTransformer(power=0.25)

    c = KNeighborsTimeSeriesClassifier()
    t12c_1 = t1 * (t2 * c)
    t12c_2 = (t1 * t2) * c
    t12c_3 = t1 * t2 * c

    assert isinstance(t12c_1, ClassifierPipeline)
    assert isinstance(t12c_2, ClassifierPipeline)
    assert isinstance(t12c_3, ClassifierPipeline)

    y_pred = c.fit(X, y).predict(X_test)

    _assert_array_almost_equal(y_pred, t12c_1.fit(X, y).predict(X_test))
    _assert_array_almost_equal(y_pred, t12c_2.fit(X, y).predict(X_test))
    _assert_array_almost_equal(y_pred, t12c_3.fit(X, y).predict(X_test))


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.classification", "sktime.dists_kernels"]),
    reason="run test only if classification or distances code has changed",
)
def test_mul_sklearn_autoadapt():
    """Test auto-adapter for sklearn in mul."""
    RAND_SEED = 42
    y = _make_classification_y(n_instances=10, random_state=RAND_SEED)
    X = _make_panel_X(n_instances=10, n_timepoints=20, random_state=RAND_SEED, y=y)
    X_test = _make_panel_X(n_instances=10, n_timepoints=20, random_state=RAND_SEED)

    from sktime.transformations.exponent import ExponentTransformer

    t1 = ExponentTransformer(power=2)
    t2 = StandardScaler()
    c = KNeighborsTimeSeriesClassifier()

    t12c_1 = t1 * (t2 * c)
    t12c_2 = (t1 * t2) * c
    t12c_3 = t1 * t2 * c

    assert isinstance(t12c_1, ClassifierPipeline)
    assert isinstance(t12c_2, ClassifierPipeline)
    assert isinstance(t12c_3, ClassifierPipeline)

    y_pred = t12c_1.fit(X, y).predict(X_test)

    _assert_array_almost_equal(y_pred, t12c_2.fit(X, y).predict(X_test))
    _assert_array_almost_equal(y_pred, t12c_3.fit(X, y).predict(X_test))


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.classification", "sktime.dists_kernels"]),
    reason="run test only if classification or distances code has changed",
)
def test_missing_unequal_tag_inference():
    """Test that ClassifierPipeline infers missing/unequal tags correctly."""
    from sktime.transformations.exponent import ExponentTransformer
    from sktime.transformations.impute import Imputer
    from sktime.transformations.padder import PaddingTransformer

    c = KNeighborsTimeSeriesClassifier()
    c1 = ExponentTransformer() * PaddingTransformer() * ExponentTransformer() * c
    c2 = ExponentTransformer() * ExponentTransformer() * c
    c3 = Imputer() * ExponentTransformer() * c
    c4 = ExponentTransformer() * Imputer() * c

    assert c1.get_tag("capability:unequal_length")
    assert not c2.get_tag("capability:unequal_length")
    assert c3.get_tag("capability:missing_values")
    assert not c4.get_tag("capability:missing_values")


def test_classifier_pipeline_reports_tabular_features():
    """Explain how to classify the output of a feature transformer."""
    from sktime.classification.dummy import DummyClassifier
    from sktime.transformations.summarize import SummaryTransformer

    y = _make_classification_y(n_instances=10, random_state=42)
    X = _make_panel_X(n_instances=10, n_timepoints=20, random_state=42, y=y)
    pipeline = SummaryTransformer() * DummyClassifier()

    with pytest.raises(TypeError, match="tabular features.*scikit-learn classifier"):
        pipeline.fit(X, y)


def test_classifier_pipeline_fits_passthrough_of_feature_transformer():
    """The output tag alone does not stop a pipeline that returns panel data."""
    from sktime.classification.dummy import DummyClassifier
    from sktime.transformations.compose import OptionalPassthrough
    from sktime.transformations.summarize import SummaryTransformer

    y = _make_classification_y(n_instances=10, random_state=42)
    X = _make_panel_X(n_instances=10, n_timepoints=20, random_state=42, y=y)
    transformer = OptionalPassthrough(SummaryTransformer(), passthrough=True)

    assert transformer.get_tag("scitype:transform-output") == "Primitives"
    (transformer * DummyClassifier()).fit(X, y)
