# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Autoregressive forecasting with graph-based aggregation of related series."""

from numbers import Integral
from operator import index

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from sktime.datatypes import update_data
from sktime.forecasting.base import BaseForecaster

__author__ = ["amohash"]


class GraphARForecaster(BaseForecaster):
    """Forecast related time series with a graph neural network.

    Each column of the target is a graph node. A shared neural network
    predicts the next value at each node from its own standardized lags and a
    weighted sum of neighboring nodes' lags. This uses the idea of concatenating
    self and neighbor features from GraphSAGE [1]_. By default the graph is
    estimated from contemporaneous Pearson correlations in the training data.
    A user-supplied adjacency matrix can encode known relationships instead.
    Multi-step forecasts feed earlier predictions back into the lag windows.

    Parameters
    ----------
    lags : int, default=5
        Number of preceding observations per node. Must be positive and
        smaller than the training series length.
    hidden_size : int, default=16
        Number of units in the shared hidden layer. Must be positive.
    epochs : int, default=50
        Number of full-batch Adam training steps. Must be positive.
    adjacency : array-like of shape (n_series, n_series), default=None
        Graph weights in target column order. Entry (i, j) weights the
        contribution of series j to series i. The diagonal is ignored and
        each nonzero row is divided by its sum of absolute weights.
        A zero row contributes no neighbor information. If None, the weights
        are estimated from the training series.
    random_state : int or None, default=None
        Seed for PyTorch weight initialization.

    Attributes
    ----------
    adjacency_ : np.ndarray of shape (n_series, n_series)
        The fitted, row-normalized graph weights.

    Notes
    -----
    Updates must provide the same target columns as the training data. They
    refresh the lag window, including when an older observation is corrected.
    With ``remember_data=True``, ``update_params=True`` also refits on all
    stored observations.

    References
    ----------
    .. [1] Hamilton, W. L., Ying, R., and Leskovec, J. (2017).
       Inductive Representation Learning on Large Graphs. NeurIPS.
       https://arxiv.org/abs/1706.02216

    Examples
    --------
    >>> from sktime.datasets import load_longley
    >>> from sktime.forecasting.graph_ar import GraphARForecaster
    >>> _, predictors = load_longley()
    >>> model = GraphARForecaster(lags=3, epochs=3, random_state=0)
    >>> model.fit(predictors).predict([1, 3]).shape
    (2, 5)
    """

    _tags = {
        "authors": ["amohash"],
        "y_inner_mtype": "pd.DataFrame",
        "capability:multivariate": True,
        "capability:exogenous": False,
        "capability:insample": False,
        "capability:update": True,
        "capability:random_state": True,
        "property:randomness": "derandomized",
        "requires-fh-in-fit": False,
        "python_dependencies": "torch",
        "tests:vm": True,
        "tests:specific": ["sktime.forecasting.tests.test_graph_ar"],
    }

    def __init__(
        self, lags=5, hidden_size=16, epochs=50, adjacency=None, random_state=None
    ):
        self.lags = lags
        self.hidden_size = hidden_size
        self.epochs = epochs
        self.adjacency = adjacency
        self.random_state = random_state
        super().__init__()

    def _fit(self, y, X=None, fh=None):
        """Fit the graph and shared neural network on observed series."""
        import torch
        from torch import nn

        for name in ("lags", "hidden_size", "epochs"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if len(y) <= self.lags:
            raise ValueError(
                "The training series must have more observations than lags."
            )

        self._scaler_ = StandardScaler()
        values = self._scaler_.fit_transform(y.to_numpy(dtype=float))
        if self.adjacency is None:
            weights = values.T @ values / len(values)
        else:
            weights = np.array(self.adjacency, dtype=float, copy=True)
            if weights.shape != (y.shape[1], y.shape[1]):
                raise ValueError("adjacency must have one row and column per series.")
            if not np.isfinite(weights).all():
                raise ValueError("adjacency must contain only finite weights.")
        np.fill_diagonal(weights, 0.0)
        row_norm = np.abs(weights).sum(axis=1, keepdims=True)
        self.adjacency_ = weights / np.where(row_norm == 0, 1.0, row_norm)

        # Each input window contains only observations preceding its target.
        windows = np.lib.stride_tricks.sliding_window_view(values, self.lags, axis=0)
        features = self._graph_features(windows[:-1])
        targets = torch.tensor(values[self.lags :], dtype=torch.float32)

        with torch.random.fork_rng(devices=[], enabled=self.random_state is not None):
            if self.random_state is not None:
                torch.random.default_generator.manual_seed(index(self.random_state))
            self._model_ = nn.Sequential(
                nn.Linear(2 * self.lags, self.hidden_size),
                nn.ReLU(),
                nn.Linear(self.hidden_size, 1),
            ).to(dtype=torch.float32)

        optimizer = torch.optim.Adam(self._model_.parameters(), lr=0.01)
        for _ in range(self.epochs):
            optimizer.zero_grad()
            predictions = self._model_(features).squeeze(-1)
            loss = nn.functional.mse_loss(predictions, targets)
            loss.backward()
            optimizer.step()
        self._model_.eval()
        self._context_ = y.iloc[-self.lags :].copy()
        return self

    def _graph_features(self, windows):
        """Join each node's own lags with the graph-weighted neighbor lags."""
        import torch

        neighbors = self.adjacency_ @ windows
        return torch.tensor(
            np.concatenate((windows, neighbors), axis=-1), dtype=torch.float32
        )

    def _predict(self, fh, X=None):
        """Roll the lag window forward and return the requested steps."""
        import torch

        steps = fh.to_relative(self.cutoff).to_numpy()
        window = self._scaler_.transform(self._context_.to_numpy(dtype=float)).T
        predictions = []
        with torch.no_grad():
            for _ in range(max(steps)):
                next_values = self._model_(self._graph_features(window)).squeeze(-1)
                next_values = next_values.numpy()
                predictions.append(next_values)
                window = np.column_stack((window[:, 1:], next_values))

        values = self._scaler_.inverse_transform(np.asarray(predictions)[steps - 1])
        return pd.DataFrame(
            values,
            index=fh.to_absolute_index(self.cutoff),
            columns=self._context_.columns,
        )

    def _check_X_y(self, X=None, y=None, y_inner_mtype=None, multivariate=None):
        """Align converted updates to the fitted graph."""
        X_inner, y_inner, X_schema, y_schema = super()._check_X_y(
            X, y, y_inner_mtype, multivariate
        )
        if y_inner is None or not hasattr(self, "_context_"):
            return X_inner, y_inner, X_schema, y_schema

        columns = self._context_.columns
        if (
            len(y_inner.columns) != len(columns)
            or not columns.isin(y_inner.columns).all()
        ):
            raise ValueError("Updates must provide the same target columns as fit.")
        y_inner = y_inner.loc[:, columns]

        # Arrays have no time index, so sktime's initial conversion starts at zero.
        if isinstance(y, np.ndarray):
            last_index = self._context_.index[-1]
            if not isinstance(last_index, Integral):
                raise ValueError("Array updates require an integer time index.")
            start = last_index + 1
            y_inner = y_inner.set_axis(pd.RangeIndex(start, start + len(y_inner)))
        return X_inner, y_inner, X_schema, y_schema

    def _update_y_X(self, y, X=None, enforce_index_type=None):
        """Keep the forecast origin when correcting past observations."""
        previous_cutoff = self.cutoff
        super()._update_y_X(y, X, enforce_index_type)
        if previous_cutoff is not None and self.cutoff[0] < previous_cutoff[0]:
            self._set_cutoff(previous_cutoff)

    def _update(self, y, X=None, update_params=True):
        """Refresh the lag window, refitting when training history is stored."""
        if update_params and self.get_config()["remember_data"]:
            # The supplied graph is positional, so refit in the original column order.
            return self._fit(self._y.loc[:, self._context_.columns])

        self._context_ = update_data(self._context_, y).iloc[-self.lags :].copy()
        return self

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return small configurations for the shared estimator tests."""
        return [
            {"lags": 1, "hidden_size": 2, "epochs": 1, "random_state": 0},
            {"lags": 3, "hidden_size": 4, "epochs": 2, "random_state": 42},
        ]
