"""Extension template for dataset objects.

Copy the example for your task into a new module. Replace the toy loader and
update the dataset name, parameters, tags, and docstring. The loader-backed
base classes implement ``load``, ``keys``, and indexing. If you subclass a
task base class directly, implement ``_load(*args)`` to return one object for
one key or a tuple of objects in the requested order for multiple keys.

Set ``n_splits`` to 0 for a dataset without a predefined split. Set it to 1
for a fixed train/test split and accept a ``split`` argument in the loader.
The base class calls the loader with ``None`` for the full dataset and with
``"TRAIN"`` or ``"TEST"`` for the corresponding split. The base class also
passes constructor parameters to the loader when the parameter names match.

Add ``python_dependencies`` or ``python_version`` tags if loading the data
requires optional packages or a specific Python version. Import any optional
packages inside the loader. Inherit the task and object-type tags from the
task-specific base class.

copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""

import numpy as np
import pandas as pd

from sktime.datasets.classification._base import _ClassificationDatasetFromLoader
from sktime.datasets.forecasting._base import _ForecastingDatasetFromLoader
from sktime.datasets.regression._base import _RegressionDatasetFromLoader
from sktime.datatypes import convert_to


def _load_forecasting_data():
    """Return the target series, or ``(y, X)`` when exogenous data is available."""
    # TODO: replace this toy data with your loader.
    index = pd.period_range("2020", periods=3, freq="M")
    return pd.Series([2.0, 3.0, 5.0], index=index)


class MyForecastingDataset(_ForecastingDatasetFromLoader):
    """Template for a univariate forecasting dataset without exogenous data.

    Examples
    --------
    >>> dataset = MyForecastingDataset()
    >>> dataset.keys()
    ['X', 'y']
    >>> dataset.load("y").tolist()
    [2.0, 3.0, 5.0]
    """

    # TODO: set metadata to match the data. In particular, set has_exogenous
    # when the loader returns X, and update the dimensions and time frequency.
    _tags = {
        "name": "my_forecasting_dataset",
        "n_splits": 0,
        "is_univariate": True,
        "has_exogenous": False,
        "n_instances": 1,
        "n_timepoints": 3,
        "frequency": "M",
    }

    loader_func = _load_forecasting_data


def _load_panel(y, split=None, return_mtype="pd-multiindex"):
    """Build toy panel data and keep its rows aligned with the targets."""
    X = np.array([[[1.0, 2.0]], [[4.0, 5.0]], [[2.0, 3.0]], [[5.0, 6.0]]])
    rows = {None: slice(None), "TRAIN": slice(0, 2), "TEST": slice(2, None)}[split]
    return convert_to(X[rows], to_type=return_mtype, as_scitype="Panel"), y[rows]


def _load_classification_data(split=None, return_mtype="pd-multiindex"):
    """Return a panel ``X`` and one class label per instance as ``(X, y)``."""
    # TODO: load your predefined split and convert the panel to return_mtype.
    return _load_panel(np.array(["low", "high", "low", "high"]), split, return_mtype)


class MyClassificationDataset(_ClassificationDatasetFromLoader):
    """Template for a time series classification dataset with a fixed split.

    Examples
    --------
    >>> dataset = MyClassificationDataset(return_mtype="numpy3D")
    >>> X_train, y_train = dataset.load("X_train", "y_train")
    >>> X_train.shape
    (2, 1, 2)
    >>> y_train.tolist()
    ['low', 'high']
    """

    # TODO: update the number of class labels and instances for each split.
    _tags = {
        "name": "my_classification_dataset",
        "n_splits": 1,
        "is_univariate": True,
        "n_instances": 4,
        "n_instances_train": 2,
        "n_instances_test": 2,
        "n_classes": 2,
    }

    loader_func = _load_classification_data


def _load_regression_data(split=None):
    """Return a panel ``X`` and one numeric target per instance as ``(X, y)``."""
    # TODO: load your own panel and its numeric targets.
    return _load_panel(np.array([1.5, 4.5, 2.5, 5.5]), split)


class MyRegressionDataset(_RegressionDatasetFromLoader):
    """Template for a time series regression dataset with a fixed split.

    Examples
    --------
    >>> dataset = MyRegressionDataset()
    >>> X_test, y_test = dataset.load("X_test", "y_test")
    >>> y_test.tolist()
    [2.5, 5.5]
    """

    # TODO: update the number of instances for each split.
    _tags = {
        "name": "my_regression_dataset",
        "n_splits": 1,
        "is_univariate": True,
        "n_instances": 4,
        "n_instances_train": 2,
        "n_instances_test": 2,
    }

    loader_func = _load_regression_data
