"""Unit tests for classifier base class functionality."""

__author__ = ["mloning", "fkiraly", "TonyBagnall", "MatthewMiddlehurst", "achieveordie"]

import pickle

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies
from sklearn.model_selection import KFold, StratifiedKFold

from sktime.classification.base import BaseClassifier
from sktime.classification.deep_learning.base import BaseDeepClassifier
from sktime.classification.distance_based import KNeighborsTimeSeriesClassifier
from sktime.classification.dummy import DummyClassifier
from sktime.tests.test_switch import run_test_module_changed
from sktime.utils._testing.estimator_checks import _assert_array_almost_equal
from sktime.utils._testing.panel import (
    _make_classification_y,
    _make_panel,
    make_classification_problem,
)


class _DummyClassifier(BaseClassifier):
    """Dummy classifier for testing base class fit/predict/predict_proba."""

    def _fit(self, X, y):
        """Fit dummy."""
        return self

    def _predict(self, X):
        """Predict dummy."""
        return self

    def _predict_proba(self, X):
        """Predict proba dummy."""
        return self


class _MultioutputClassifier(BaseClassifier):
    """Classifier that gets all columns of a multioutput y in one call of _fit."""

    _tags = {"capability:multioutput": True, "y_inner_mtype": "numpy2D"}

    def _fit(self, X, y):
        self.clf_ = KNeighborsTimeSeriesClassifier().fit(X, y)
        return self

    def _predict(self, X):
        return np.asarray(self.clf_.predict(X))

    def _predict_proba(self, X):
        return self.clf_.predict_proba(X)


class _DummyComposite(_DummyClassifier):
    """Dummy classifier for testing base class fit/predict/predict_proba."""

    def __init__(self, foo):
        self.foo = foo


class _DummyDeepClassifierEmpty(BaseDeepClassifier):
    """Dummy Deep Classifier for testing empty base deep class save utilities."""

    def __init__(self):
        super().__init__()

    def build_model(self, input_shape, n_classes, **kwargs):
        return None

    def _fit(self, X, y):
        return self


class _DummyDeepClassifierFull(BaseDeepClassifier):
    """Dummy Deep Classifier to test serialization capabilities."""

    def __init__(
        self,
        optimizer,
    ):
        super().__init__()
        self.optimizer = optimizer

    def build_model(self, input_shape, n_classes, **kwargs):
        return None

    def _fit(self, X, y):
        return self


class _DummyHandlesAllInput(BaseClassifier):
    """Dummy classifier for testing base class fit/predict/predict_proba."""

    _tags = {
        "capability:multivariate": True,
        "capability:unequal_length": True,
        "capability:missing_values": True,
    }

    def _fit(self, X, y):
        """Fit dummy."""
        return self

    def _predict(self, X):
        """Predict dummy."""
        return self

    def _predict_proba(self, X):
        """Predict proba dummy."""
        return self


class _DummyConvertPandas(BaseClassifier):
    """Dummy classifier for testing base class fit/predict/predict_proba."""

    _tags = {
        "X_inner_mtype": "nested_univ",  # which type do _fit/_predict, support for X?
    }

    def _fit(self, X, y):
        """Fit dummy."""
        return self

    def _predict(self, X):
        """Predict dummy."""
        return self

    def _predict_proba(self, X):
        """Predict proba dummy."""
        return self


multivariate_message = r"multivariate series"
missing_message = r"missing values"
unequal_message = r"unequal length series"


@pytest.mark.skipif(
    not run_test_module_changed("sktime.classification"),
    reason="test only if anything in sktime.classification module has changed",
)
def test_base_classifier_fit():
    """Test function for the BaseClassifier class fit.

    Test fit. It should:
    1. Work with 2D, 3D and DataFrame for X and nparray for y.
    2. Calculate the number of classes and record the fit time.
    3. have self.n_jobs set or throw  an exception if the classifier can
    multithread.
    4. Set the class dictionary correctly.
    5. Set is_fitted after a call to _fit.
    6. Return self.
    """
    dummy = _DummyClassifier()
    cases = 5
    length = 10
    test_X1 = np.random.uniform(-1, 1, size=(cases, length))
    test_X2 = np.random.uniform(-1, 1, size=(cases, 2, length))
    test_X3 = _create_example_dataframe(cases=cases, dimensions=1, length=length)
    test_X4 = _create_example_dataframe(cases=cases, dimensions=3, length=length)
    test_y1 = np.random.randint(0, 2, size=(cases))
    test_y2 = pd.DataFrame({"0": [1] * cases, "1": [0] * cases})
    result = dummy.fit(test_X1, test_y1)
    assert result is dummy
    result = dummy.fit(test_X3, test_y2)
    assert result is dummy
    with pytest.raises(ValueError, match=multivariate_message):
        result = dummy.fit(test_X2, test_y1)
    assert result is dummy
    result = dummy.fit(test_X3, test_y1)
    assert result is dummy
    with pytest.raises(ValueError, match=multivariate_message):
        result = dummy.fit(test_X4, test_y1)
    assert result is dummy


TF = [True, False]


@pytest.mark.skipif(
    not run_test_module_changed("sktime.classification"),
    reason="test only if anything in sktime.classification module has changed",
)
@pytest.mark.parametrize("missing", TF)
@pytest.mark.parametrize("multivariate", TF)
@pytest.mark.parametrize("unequal", TF)
def test_check_capabilities(missing, multivariate, unequal):
    """Test the checking of capabilities.

    There are eight different combinations to be tested with a classifier that can
    handle it and that cannot. Obvs could loop, but I think its clearer to just
    explicitly test;
    """
    X_metadata = {
        "has_nans": missing,
        "is_univariate": not multivariate,
        "is_equal_length": not unequal,
    }
    handles_none = _DummyClassifier()
    handles_none_composite = _DummyComposite(_DummyClassifier())

    # checks that errors are raised
    if missing:
        with pytest.raises(ValueError, match=missing_message):
            handles_none._check_capabilities(X_metadata)
    if multivariate:
        with pytest.raises(ValueError, match=multivariate_message):
            handles_none._check_capabilities(X_metadata)
    if unequal:
        with pytest.raises(ValueError, match=unequal_message):
            handles_none._check_capabilities(X_metadata)
    if not missing and not multivariate and not unequal:
        handles_none._check_capabilities(X_metadata)

    if missing:
        with pytest.warns(UserWarning, match=missing_message):
            handles_none_composite._check_capabilities(X_metadata)
    if multivariate:
        with pytest.warns(UserWarning, match=multivariate_message):
            handles_none_composite._check_capabilities(X_metadata)
    if unequal:
        with pytest.warns(UserWarning, match=unequal_message):
            handles_none_composite._check_capabilities(X_metadata)
    if not missing and not multivariate and not unequal:
        handles_none_composite._check_capabilities(X_metadata)

    handles_all = _DummyHandlesAllInput()
    handles_all._check_capabilities(X_metadata)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.classification"),
    reason="test only if anything in sktime.classification module has changed",
)
def test_convert_input():
    """Test the conversions from dataframe to numpy.

    1. Pass a 2D numpy X, get a 3D numpy X
    2. Pass a 3D numpy X, get a 3D numpy X
    3. Pass a pandas numpy X, equal length, get a 3D numpy X
    4. Pass a pd.Series y, get a pd.Series back
    5. Pass a np.ndarray y, get a pd.Series back
    """

    def _internal_convert(X, y=None):
        return BaseClassifier._internal_convert(None, X, y)

    cases = 5
    length = 10
    test_X1 = np.random.uniform(-1, 1, size=(cases, length))
    test_X2 = np.random.uniform(-1, 1, size=(cases, 2, length))
    tester = _DummyClassifier()
    tempX = tester._convert_X(test_X2, "numpy3D")
    assert tempX.shape[0] == cases and tempX.shape[1] == 2 and tempX.shape[2] == length
    instance_list = []
    for _ in range(0, cases):
        instance_list.append(pd.Series(np.random.randn(10)))
    test_X3 = _create_example_dataframe(cases=cases, dimensions=1, length=length)
    test_X4 = _create_example_dataframe(cases=cases, dimensions=3, length=length)
    tempX = tester._convert_X(test_X3, "nested_univ")
    assert tempX.shape[0] == cases and tempX.shape[1] == 1 and tempX.shape[2] == length
    tempX = tester._convert_X(test_X4, "nested_univ")
    assert tempX.shape[0] == cases and tempX.shape[1] == 3 and tempX.shape[2] == length
    tester = _DummyConvertPandas()
    tempX = tester._convert_X(test_X2, "numpy3D")
    assert isinstance(tempX, pd.DataFrame)
    assert tempX.shape[0] == cases
    assert tempX.shape[1] == 2
    test_y1 = np.random.randint(0, 1, size=(cases))
    test_y1 = pd.Series(test_y1)
    tempX, tempY = _internal_convert(test_X1, test_y1)
    assert isinstance(tempY, pd.Series)
    assert isinstance(tempX, np.ndarray)
    assert tempX.ndim == 3


@pytest.mark.skipif(
    not run_test_module_changed("sktime.classification"),
    reason="test only if anything in sktime.classification module has changed",
)
def test__check_classifier_input():
    """Test for valid estimator format.

    1. Test correct: X: np.array of 2 and 3 dimensions vs y:np.array and np.Series
    2. Test correct: X: pd.DataFrame with 1 and 3 cols vs y:np.array and np.Series
    3. Test incorrect: X with fewer cases than y
    4. Test incorrect: y as a list
    5. Test incorrect: too few cases or too short a series
    """
    clf = _DummyClassifier()

    def _check_classifier_input(X, y=None, enforce_min_instances=1):
        return clf._check_input(X, y, enforce_min_instances)

    # 1. Test correct: X: np.array of 2 and 3 dimensions vs y:np.array and np.Series
    test_X1 = np.random.uniform(-1, 1, size=(5, 10))
    test_X2 = np.random.uniform(-1, 1, size=(5, 2, 10))
    test_y1 = np.random.randint(0, 1, size=5)
    test_y2 = pd.Series(np.random.randn(5))
    _check_classifier_input(test_X2)
    _check_classifier_input(test_X2, test_y1)
    _check_classifier_input(test_X2, test_y2)
    # 2. Test correct: X: pd.DataFrame with 1 (univariate) and 3 cols(multivariate) vs
    # y:np.array and np.Series
    test_X3 = _create_nested_dataframe(5, 1, 10)
    test_X4 = _create_nested_dataframe(5, 3, 10)
    _check_classifier_input(test_X3, test_y1)
    _check_classifier_input(test_X4, test_y1)
    _check_classifier_input(test_X3, test_y2)
    _check_classifier_input(test_X4, test_y2)
    # 3. Test incorrect: X with fewer cases than y
    test_X5 = np.random.uniform(-1, 1, size=(3, 4, 10))
    with pytest.raises(ValueError, match=r".*Mismatch in number of cases*."):
        _check_classifier_input(test_X5, test_y1)
    # 4. Test incorrect data type: y is a List
    test_y3 = [1, 2, 3, 4, 5]
    with pytest.raises(TypeError, match="must be in an sktime compatible format"):
        _check_classifier_input(test_X1, test_y3)
    # 5. Test incorrect: too few cases or too short a series
    with pytest.raises(ValueError, match=r".*Minimum number of cases required*."):
        _check_classifier_input(test_X2, test_y1, enforce_min_instances=6)


def _create_example_dataframe(cases=5, dimensions=1, length=10):
    """Create a simple data frame set of time series (X) for testing."""
    test_X = pd.DataFrame(dtype=np.float32)
    for i in range(0, dimensions):
        instance_list = []
        for _ in range(0, cases):
            instance_list.append(pd.Series(np.random.randn(length)))
        test_X["dimension_" + str(i)] = instance_list
    return test_X


def _create_nested_dataframe(cases=5, dimensions=1, length=10):
    testy = pd.DataFrame(dtype=np.float32)
    for i in range(0, dimensions):
        instance_list = []
        for _ in range(0, cases):
            instance_list.append(pd.Series(np.random.randn(length)))
        testy["dimension_" + str(i + 1)] = instance_list
    return testy


def _create_unequal_length_nested_dataframe(cases=5, dimensions=1, length=10):
    testy = pd.DataFrame(dtype=np.float32)
    for i in range(0, dimensions):
        instance_list = []
        for _ in range(0, cases - 1):
            instance_list.append(pd.Series(np.random.randn(length)))
        instance_list.append(pd.Series(np.random.randn(length - 1)))
        testy["dimension_" + str(i + 1)] = instance_list

    return testy


MTYPES = ["numpy3D", "pd-multiindex", "df-list", "numpyflat", "nested_univ"]


@pytest.mark.skipif(
    not run_test_module_changed("sktime.classification"),
    reason="test only if anything in sktime.classification module has changed",
)
@pytest.mark.parametrize("mtype", MTYPES)
def test_input_conversion_fit_predict(mtype):
    """Test that base class lets all Panel mtypes through."""
    y = _make_classification_y()
    X = _make_panel(return_mtype=mtype)

    clf = DummyClassifier()
    clf.fit(X, y)
    clf.predict(X)

    clf = _DummyConvertPandas()
    clf.fit(X, y)
    clf.predict(X)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.classification"),
    reason="test only if anything in sktime.classification module has changed",
)
@pytest.mark.parametrize("method", ["fit_predict", "fit_predict_proba"])
def test_fit_predict_change_state(method):
    """Test change_state flag in fit_predict, fit_predict_proba works as intended."""
    X, y = make_classification_problem()

    clf = KNeighborsTimeSeriesClassifier()

    y_pred = getattr(clf, method)(X, y, change_state=False)
    assert not clf.is_fitted

    y_pred_post_fit = getattr(clf, method)(X, y, change_state=True)
    assert clf.is_fitted

    y_pred_post_fit2 = getattr(clf, method)(X, y, change_state=False)
    assert clf.is_fitted

    # get output from fit and predict or predict_proba
    clf = KNeighborsTimeSeriesClassifier()
    normal_method = method.partition("_")[2]
    y_pred_normal = getattr(clf.fit(X, y), normal_method)(X)

    # all the above outputs should be equal
    _assert_array_almost_equal(y_pred_normal, y_pred)
    _assert_array_almost_equal(y_pred_post_fit, y_pred)
    _assert_array_almost_equal(y_pred_post_fit, y_pred_post_fit2)

    assert len(y_pred) == len(y)
    if method == "fit_predict_proba":
        n_cl = len(y.unique())
        assert y_pred.shape[1] == n_cl


@pytest.mark.skipif(
    not run_test_module_changed("sktime.classification"),
    reason="test only if anything in sktime.classification module has changed",
)
@pytest.mark.parametrize("y_multivariate", [True, False])
@pytest.mark.parametrize("method", ["fit_predict", "fit_predict_proba"])
def test_fit_predict_cv(method, y_multivariate):
    """Test cv argument in fit_predict, fit_predict_proba."""
    X, y = make_classification_problem()
    n_cl = len(y.unique())

    if y_multivariate:
        y = pd.concat([y, y], axis=1)
        y = pd.DataFrame(y)

    clf = KNeighborsTimeSeriesClassifier()
    clf.random_state = 42
    cv = KFold(3, random_state=42, shuffle=True)

    y_pred_cv_int = getattr(clf, method)(X, y, cv=3, change_state=False)
    y_pred_cv_obj = getattr(clf, method)(X, y, cv=cv, change_state=False)
    assert not clf.is_fitted

    _assert_array_almost_equal(y_pred_cv_int, y_pred_cv_obj)
    assert not np.any(np.asarray(y_pred_cv_int) == -1)

    assert len(y) == len(y_pred_cv_int)

    n_var = y.shape[1] if y_multivariate else 1
    if method == "fit_predict_proba" and not y_multivariate:
        assert y_pred_cv_int.shape[1] == n_cl * n_var

    # check that state is same as self.fit(X, y) if change_state=True
    y_pred_cv_obj_fit = getattr(clf, method)(X, y, cv=cv, change_state=True)
    assert clf.is_fitted

    # get output from fit and predict or predict_proba
    clf = KNeighborsTimeSeriesClassifier()
    normal_method = method.partition("_")[2]
    y_pred_normal = getattr(clf.fit(X, y), normal_method)(X)

    _assert_array_almost_equal(y_pred_normal, y_pred_cv_obj_fit)


def _fit_predict_by_fold(clf, X, y, cv, method):
    """Expected output of fit_predict with cv, for X numpy3D and y numpy1D."""
    classes = np.unique(y)
    y_pred = [None] * len(y)
    for train_ix, test_ix in cv.split(X, y):
        clf_fold = clf.clone().fit(X[train_ix], y[train_ix])
        for i in test_ix:
            y_pred[i] = getattr(clf_fold, method)(X[[i]])[0]
            if method == "predict_proba":
                # columns should be all classes, including those not in the fold
                proba = dict(zip(clf_fold.classes_, y_pred[i]))
                y_pred[i] = [proba.get(c, 0) for c in classes]
    return np.array(y_pred)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.classification", "sktime.base"]),
    reason="test only if anything in classification or base module has changed",
)
@pytest.mark.parametrize("cv", [KFold(3), StratifiedKFold(3)])
@pytest.mark.parametrize("y_container", [np.asarray, pd.Series, pd.DataFrame])
@pytest.mark.parametrize("labels", [[0, 1, 2], ["a", "bb", "ccc"], [False, True, True]])
@pytest.mark.parametrize("method", ["predict", "predict_proba"])
def test_fit_predict_cv_label_types(method, labels, y_container, cv):
    """Test fit_predict, fit_predict_proba with cv for different types of labels.

    ``y`` is sorted, so with ``KFold(3)``, each fold has a class not seen in training.
    """
    X = _make_panel(n_instances=12, random_state=42, return_mtype="numpy3D")
    y = np.repeat(labels, 4)
    clf = KNeighborsTimeSeriesClassifier()

    y_pred = getattr(clf, f"fit_{method}")(X, y_container(y), cv=cv, change_state=False)
    y_expected = _fit_predict_by_fold(clf, X, y, cv, method)

    assert isinstance(y_pred, np.ndarray)
    np.testing.assert_array_equal(y_pred, y_expected)


@pytest.mark.skipif(
    not run_test_module_changed(["sktime.classification", "sktime.base"]),
    reason="test only if anything in classification or base module has changed",
)
@pytest.mark.parametrize(
    "a, b",
    [
        ([0, 1, 2], [0, 1]),
        ([7, 42, 42], [42, 42]),  # single class in the first training fold
        ([42, 42, 42], [42, 42]),  # single class in y
    ],
)
@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("as_numpy", [True, False])
@pytest.mark.parametrize("method", ["predict", "predict_proba"])
def test_fit_predict_cv_multioutput(method, as_numpy, native, a, b):
    """Test fit_predict with cv for multioutput y, by column or passed to _fit."""
    X = _make_panel(n_instances=12, random_state=42, return_mtype="numpy3D")
    y = pd.DataFrame({"a": np.repeat(a, 4), "b": np.tile(b, 6)})
    y.index = y.index + 42
    clf = KNeighborsTimeSeriesClassifier()
    clf_multi = _MultioutputClassifier() if native else clf
    cv = KFold(3)

    y_passed = y.to_numpy() if as_numpy else y
    y_pred = getattr(clf_multi, f"fit_{method}")(X, y_passed, cv, change_state=False)
    y_expected = [
        _fit_predict_by_fold(clf, X, y[col].to_numpy(), cv, method) for col in y
    ]

    np.testing.assert_array_equal(y_pred, np.column_stack(y_expected))
    # same type and columns as without cv
    y_pred_no_cv = getattr(clf_multi.fit(X, y_passed), method)(X)
    assert type(y_pred) is type(y_pred_no_cv)
    if isinstance(y_pred, pd.DataFrame):
        assert y_pred.columns.equals(y_pred_no_cv.columns)
    if not as_numpy:
        assert y_pred.index.equals(y.index)


@pytest.mark.skipif(
    not run_test_module_changed("sktime.classification"),
    reason="test only if anything in sktime.classification module has changed",
)
@pytest.mark.parametrize("method", ["predict", "predict_proba"])
def test_predict_single_class(method):
    """Test return of predict/_proba in case only single class seen in fit."""
    X, y = make_classification_problem()
    y[:] = 42
    n_instances = 10
    X_test = X[:n_instances]

    clf = KNeighborsTimeSeriesClassifier()

    clf.fit(X, y)
    y_pred = getattr(clf, method)(X_test)

    if method == "predict":
        assert isinstance(y_pred, np.ndarray)
        assert y_pred.ndim == 1
        assert y_pred.shape == (n_instances,)
        assert all(list(y_pred == 42))
    if method == "predict_proba":
        assert isinstance(y_pred, np.ndarray)
        assert y_pred.ndim == 2
        assert y_pred.shape == (n_instances, 1)
        assert all(list(y_pred == 1))


@pytest.mark.skipif(
    not run_test_module_changed("sktime.classification"),
    reason="test only if anything in sktime.classification module has changed",
)
@pytest.mark.parametrize("change_state", [True, False])
@pytest.mark.parametrize("cv", [None, KFold(3, random_state=42, shuffle=True)])
@pytest.mark.parametrize("method", ["fit_predict", "fit_predict_proba"])
def test_fit_predict_single_class(method, cv, change_state):
    """Test return of fit_predict/_proba in case only single class seen in fit."""
    X, y = make_classification_problem()
    y[:] = 42
    n_instances = len(X)

    clf = KNeighborsTimeSeriesClassifier()

    y_pred = getattr(clf, method)(X, y, cv=cv, change_state=change_state)

    if method == "fit_predict":
        assert isinstance(y_pred, np.ndarray)
        assert y_pred.ndim == 1
        assert y_pred.shape == (n_instances,)
        assert all(list(y_pred == 42))
    if method == "fit_predict_proba":
        assert isinstance(y_pred, np.ndarray)
        assert y_pred.ndim == 2
        assert y_pred.shape == (n_instances, 1)
        assert all(list(y_pred == 1))


@pytest.mark.skipif(
    not _check_soft_dependencies("tensorflow", severity="none")
    or not run_test_module_changed("sktime.classification"),
    reason="skip test if required soft dependency not available",
)
def test_deep_estimator_empty():
    """Check if serialization works for empty dummy."""
    empty_dummy = _DummyDeepClassifierEmpty()
    serialized_empty = pickle.dumps(empty_dummy)
    deserialized_empty = pickle.loads(serialized_empty)
    assert empty_dummy.__dict__ == deserialized_empty.__dict__


@pytest.mark.skipif(
    not _check_soft_dependencies("tensorflow", severity="none")
    or not run_test_module_changed("sktime.classification"),
    reason="skip test if required soft dependency not available",
)
@pytest.mark.parametrize("optimizer", [None, "adam", "object-adamax"])
def test_deep_estimator_full(optimizer):
    """Check if serialization works for full dummy."""
    from tensorflow.keras.optimizers import Adamax, Optimizer, serialize

    if optimizer == "object-adamax":
        optimizer = Adamax()

    full_dummy = _DummyDeepClassifierFull(optimizer)
    serialized_full = pickle.dumps(full_dummy)
    deserialized_full = pickle.loads(serialized_full)

    if isinstance(optimizer, Optimizer):
        # assert same configuration of optimizer
        assert serialize(full_dummy.__dict__["optimizer"]) == serialize(
            deserialized_full.__dict__["optimizer"]
        )
        assert serialize(full_dummy.optimizer) == serialize(deserialized_full.optimizer)

        # assert weights of optimizers are same
        assert full_dummy.optimizer.variables == deserialized_full.optimizer.variables

        # remove optimizers from both to do full dict check,
        # since two different objects
        del full_dummy.__dict__["optimizer"]
        del deserialized_full.__dict__["optimizer"]

    # check if components are same
    assert full_dummy.__dict__ == deserialized_full.__dict__


DUMMY_EST_PARAMETERS_FOO = [None, 10.3, "string", {"key": "value"}, lambda x: x**2]


@pytest.mark.skipif(
    not _check_soft_dependencies("cloudpickle", severity="none")
    or not run_test_module_changed("sktime.classification"),
    reason="skip test if required soft dependency not available",
)
@pytest.mark.parametrize("foo", DUMMY_EST_PARAMETERS_FOO)
def test_save_estimator_using_cloudpickle(foo):
    """Check if serialization works with cloudpickle."""
    from sktime.base._serialize import load

    est = _DummyComposite(foo)

    serialized = est.save(serialization_format="cloudpickle")
    loaded_est = load(serialized)

    if callable(foo):
        assert est.foo(2) == loaded_est.foo(2)
    else:
        assert est.foo == loaded_est.foo
