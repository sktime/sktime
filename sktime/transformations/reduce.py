"""Tabularizer transform, for pipelining."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["mloning", "fkiraly", "kcc-lion"]
__all__ = ["Tabularizer"]

import warnings

import numpy as np
import pandas as pd

from sktime.datatypes import convert, convert_to
from sktime.transformations.base import BaseTransformer


class Tabularizer(BaseTransformer):
    """A transformer that turns time series/panel data into tabular data.

    This estimator converts nested pandas dataframe containing time-series/panel data
    with numpy arrays or pandas Series in dataframe cells into a tabular pandas
    dataframe with only primitives in cells. This is useful for transforming time-
    series/panel data into a format that is accepted by standard validation learning
    algorithms (as in sklearn).
    """

    _tags = {
        "authors": ["mloning", "fkiraly", "kcc-lion"],
        "fit_is_empty": True,
        "capability:multivariate": True,
        "scitype:transform-input": "Series",
        # what is the scitype of X: Series, or Panel
        "scitype:transform-output": "Primitives",
        # what is the scitype of y: None (not needed), Primitives, Series, Panel
        "scitype:instancewise": True,  # is this an instance-wise transform?
        "X_inner_mtype": ["nested_univ", "numpy3D"],
        # which mtypes do _fit/_predict support for X?
        "y_inner_mtype": "None",  # and for y?
    }

    def _transform(self, X, y=None):
        """Transform nested pandas dataframe into tabular dataframe.

        Parameters
        ----------
        X : pandas DataFrame or 3D np.ndarray
            panel of time series to transform
        y : ignored argument for interface compatibility

        Returns
        -------
        Xt : pandas DataFrame
            Transformed dataframe with only primitives in cells.
        """
        Xt = convert_to(X, to_type="numpyflat", as_scitype="Panel")
        return Xt

    def inverse_transform(self, X, y=None):
        """Transform tabular pandas dataframe into nested dataframe.

        Parameters
        ----------
        X : pandas DataFrame
            Tabular dataframe with primitives in cells.
        y : array-like, optional (default=None)

        Returns
        -------
        Xt : pandas DataFrame
            Transformed dataframe with series in cells.
        """
        Xt = convert(X, from_type="numpyflat", to_type="numpy3D", as_scitype="Panel")
        return Xt


class TimeBinner(BaseTransformer):
    """Turns time series/panel data into tabular data based on intervals.

    This estimator converts panel time series into a tabular representation
    with only primitives in cells. The primitives are calculated based on
    intervals defined by the IntervalIndex and aggregated by aggfunc.
    Unequal-length series are supported.

    This is useful for transforming time-series/panel data
    into a format that is accepted by standard validation learning
    algorithms (as in sklearn).

    Parameters
    ----------
    idx : pd.IntervalIndex
        IntervalIndex defining intervals considered by aggfunc
    aggfunc : callable
        Function used to aggregate the values in intervals.
        Should have signature 1D -> float and defaults
        to mean if None
    """

    _tags = {
        "authors": ["kcc-lion", "fkiraly", "shubham5080"],
        "maintainers": ["kcc-lion"],
        "fit_is_empty": True,
        "capability:multivariate": True,
        "scitype:transform-input": "Series",
        # what is the scitype of X: Series, or Panel
        "scitype:transform-output": "Primitives",
        # what is the scitype of y: None (not needed), Primitives, Series, Panel
        "scitype:instancewise": True,  # is this an instance-wise transform?
        "X_inner_mtype": "pd-multiindex",  # replace nested_univ (#10716)
        # which mtypes do _fit/_predict support for X?
        "y_inner_mtype": "None",  # and for y?
        "capability:unequal_length": True,
        "capability:categorical_in_X": False,
    }

    def __init__(self, idx, aggfunc=None):
        assert isinstance(idx, pd.IntervalIndex), (
            "idx should be of type pd.IntervalIndex"
        )
        self.aggfunc = aggfunc
        if self.aggfunc is None:
            self._aggfunc = np.mean
            warnings.warn(
                "No aggfunc was passed, defaulting to mean",
                stacklevel=2,
            )
        else:
            assert callable(aggfunc), (
                "aggfunc should be callable withsignature 1D -> float"
            )
            if aggfunc.__name__ == "<lambda>":
                warnings.warn(
                    "Save and load will not work with lambda functions",
                    stacklevel=2,
                )
            self._aggfunc = self.aggfunc
        self.idx = idx

        super().__init__()

    def _transform(self, X, y=None):
        """Transform X and return a transformed version.

        private _transform containing core logic, called from transform

        Parameters
        ----------
        X : pd.DataFrame of mtype pd-multiindex
            Panel to transform. Instance and time are the two index levels,
            so series in the panel may have different lengths.
        y : Series or Panel of mtype y_inner_mtype, default=None
            Additional data, e.g., labels for transformation

        Returns
        -------
        Xt : pd.DataFrame
            Tabular primitives from interval aggregates per variable
        """
        instances = X.index.get_level_values(0).unique()
        rows = []
        for inst in instances:
            Xi = X.xs(inst, level=0)
            # Bin each series on its own time index so unequal lengths stay aligned
            # to the same IntervalIndex.
            feats = []
            for col in Xi.columns:
                # Shared pd-multiindex rows pad timestamps a variable does not
                # observe. Aggregate only that variable's present values.
                series = Xi[col].dropna()
                bins = pd.cut(series.index, bins=self.idx, include_lowest=True)

                def _aggregate_bin(values):
                    if len(values) == 0:
                        try:
                            return float(self._aggfunc(values))
                        except (ValueError, IndexError, ZeroDivisionError):
                            return np.nan
                    return float(self._aggfunc(values))

                aggregated = series.groupby(bins, observed=False).apply(_aggregate_bin)
                aggregated = aggregated.reindex(self.idx)
                feats.extend(np.asarray(aggregated, dtype=float).tolist())
            rows.append(feats)

        return pd.DataFrame(np.asarray(rows, dtype=float), index=instances)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return ``"default"`` set.
            There are currently no reserved values for transformers.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            ``MyClass(**params)`` or ``MyClass(**params[i])`` creates a valid test
            instance.
            ``create_test_instance`` uses the first (or only) dictionary in ``params``
        """
        import pandas as pd

        idx = pd.interval_range(start=0, end=100, freq=10, closed="left")
        return [
            {"idx": idx},
            {"idx": idx, "aggfunc": np.median},
            {"idx": idx, "aggfunc": np.sum},
        ]
