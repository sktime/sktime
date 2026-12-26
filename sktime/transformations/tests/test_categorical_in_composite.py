"""Tests for checking composites with categorical data."""

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder

from sktime.tests.test_switch import run_test_module_changed
from sktime.transformations.adapt import TabularToSeriesAdaptor
from sktime.transformations.boxcox import BoxCoxTransformer
from sktime.transformations.compose import ColumnEnsembleTransformer
from sktime.transformations.subset import ColumnSelect


@pytest.mark.skipif(
    not run_test_module_changed("sktime.transformations")
    or _check_soft_dependencies("scikit-learn<1.6", severity="none"),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_pipeline_with_categorical():
    """Test pipeline which can handle categorical inputs.

    Estimators used are ColumnSelect and OneHotEncoder which can both handle
    categorical so no error is expected to be raised.
    """

    y = pd.DataFrame({"var_0": [1, 2, 3, 4, 5, 6]})
    X = pd.DataFrame(
        {"var_1": ["a", "b", "c", "a", "b", "c"], "var_2": [1, 2, 3, 4, 5, 6]}
    )

    enc = TabularToSeriesAdaptor(OneHotEncoder(), pooling="global")
    pipeline = ColumnSelect(columns=["var_1"]) * enc

    pipeline.fit_transform(X, y)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.transformations")
    or _check_soft_dependencies("scikit-learn<1.6", severity="none"),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_ColumnEnsemble_with_categorical():
    df = pd.DataFrame(
        {"categorical": ["a", "b", "c", "a", "b", "c"], "num_col": [1, 2, 3, 4, 5, 6]}
    )

    encoder = TabularToSeriesAdaptor(LabelEncoder(), pooling="global")
    trafo = ColumnEnsembleTransformer(
        transformers=[
            ("trafo", BoxCoxTransformer(), "num_col"),
            ("encoder", encoder, "categorical"),
        ]
    )
    trafo.fit_transform(df)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.transformations"),
    reason="run test only if anything in sktime.transformations module has changed",
)
@pytest.mark.parametrize("fit_in_transform", [False, True])
def test_ColumnEnsemble_with_default_sklearn_encoder(fit_in_transform):
    """Test sklearn encoders of categoricals with default input_type, see #8233."""
    index = pd.date_range("2020-01-01", periods=4)
    # strings of numbers check that categories are not silently coerced to float
    df = pd.DataFrame({"cat": ["1", "x", "1", "y"], "num": [1, 2, 3, 4]}, index=index)

    encoder = TabularToSeriesAdaptor(OneHotEncoder(), fit_in_transform=fit_in_transform)
    trafo = ColumnEnsembleTransformer(
        [("encoder", encoder, ["cat"])], remainder="passthrough"
    )
    Xt = trafo.fit_transform(df)

    expected = [[1, 0, 0, 1], [0, 1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 4]]
    np.testing.assert_array_equal(Xt.to_numpy(), expected)
    assert Xt.index.equals(index)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.transformations"),
    reason="run test only if anything in sktime.transformations module has changed",
)
def test_default_sklearn_encoder_inverse_and_numeric():
    """Test inverse for categorical data, and that numeric data is still numpy."""
    index = pd.date_range("2020-01-01", periods=3)

    X = pd.DataFrame({"a": ["1", "x", "1"], "b": ["u", "v", "w"]}, index=index)
    encoder = TabularToSeriesAdaptor(OrdinalEncoder())
    Xt = encoder.fit_transform(X)
    np.testing.assert_array_equal(Xt.to_numpy(), [[0, 0], [1, 1], [0, 2]])
    X_inv = encoder.inverse_transform(Xt)
    assert X_inv.to_numpy().tolist() == X.to_numpy().tolist()
    assert X_inv.index.equals(index)

    X = pd.DataFrame({"a": [3, 5, 3]}, index=index)
    encoder = TabularToSeriesAdaptor(OrdinalEncoder())
    Xt = encoder.fit_transform(X)
    pd.testing.assert_frame_equal(Xt, pd.DataFrame({"a": [0.0, 1, 0]}, index=index))
    # sklearn sets this attribute only if data was passed as pandas.DataFrame
    assert not hasattr(encoder.transformer_, "feature_names_in_")


@pytest.mark.skipif(
    not run_test_module_changed("sktime.transformations"),
    reason="run test only if anything in sktime.transformations module has changed",
)
def test_explicit_numpy_input_type_raises_on_categorical():
    """Test that input_type="numpy" still raises for categorical data."""
    X = pd.DataFrame({"a": ["x", "y"]})
    with pytest.raises(TypeError, match="categorical"):
        TabularToSeriesAdaptor(OneHotEncoder(), input_type="numpy").fit(X)
