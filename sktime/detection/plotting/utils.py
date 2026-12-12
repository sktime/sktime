#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Utility class for plotting functionality."""

import numpy as np
import pandas as pd
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.utils.validation.forecasting import check_X

__all__ = [
    "plot_series_with_anomalies",
    "plot_series_with_anomaly_intervals",
    "plot_series_with_change_points",
    "plot_time_series_with_change_points",
    "plot_time_series_with_profiles",
]

__author__ = ["patrickzib"]


def plot_time_series_with_change_points(
    ts_name,
    ts,
    true_cps,
    font_size=16,
    true_cps_dates=None,
    legend=True,
    ax=None,
    **kwargs,
):
    """Plot the time series with the known change points.

    Parameters
    ----------
    ts_name: str
        the name of the time series (dataset) to be annotated
    ts: array-like, shape = [n]
        the univariate time series of length n to be annotated
    true_cps: array-like, dtype=int
        the known change points
        these are highlighted in the time series as vertical lines
    true_cps_dates: array-like, optional
        the timestamps of true_cps
        should have the same length as `true_cps`
    font_size: int (default = 16)
        for plotting
    legend: bool, (default = True)
        whether a legend should be added
    ax : matplotlib.axes.Axes, optional (default=None)
        Axes on which to draw the plot. If None, a new figure and axes are created.
    **kwargs: other parameters of plt.plot, optional
        the other parameter accepted now is `figsize`, which is
        a parameter to set the size of the figure.

    Returns
    -------
    fig : matplotlib.figure.Figure

    ax : matplotlib.axes.Axes
        Axes object containing the plot
    """
    # Checks availability of plotting libraries
    _check_soft_dependencies("matplotlib")
    import matplotlib.pyplot as plt

    ts = check_X(ts)

    if ax is None:
        figsize = kwargs.get("figsize", (20, 5))
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    true_cps = np.sort(true_cps)
    segments = [0] + list(true_cps) + [ts.shape[0]]

    for idx in np.arange(0, len(segments) - 1):
        ax.plot(
            range(segments[idx], segments[idx + 1]),
            ts[segments[idx] : segments[idx + 1]],
        )

    lim1, lim2 = ax.get_ylim()

    for i, idx in enumerate(true_cps):
        ax.vlines(idx, lim1, lim2, linestyles="--", label=str(i) + "-th-CPT")

    if true_cps_dates is not None:
        ax.set_xticks(true_cps, true_cps_dates)

    if legend:
        ax.legend(loc="best")

    ax.set_title(ts_name, fontsize=font_size)
    return fig, ax


def plot_time_series_with_profiles(
    ts_name,
    ts,
    profiles,
    true_cps=None,
    found_cps=None,
    score_name="ClaSP Score",
    font_size=16,
):
    """Plot TS with known and found change points and profiles from segmentation.

    Parameters
    ----------
    ts_name: str
        the name of the time series (dataset) to be annotated
    ts: array-like, shape=[n]
        the univariate time series of length n to be annotated.
        the time series is plotted as the first subplot.
    profiles: array-like, shape=[n-m+1, n_cpts], dtype=float
        the n_cpts profiles computed by the method used
        the profiles are plotted as subsequent subplots to the time series.
    true_cps: array-like, dtype=int
        the known change points.
        these are highlighted in the time series subplot as vertical lines
    found_cps: array-like, shape=[n_cpts], dtype=int
        the found change points
        these are highlighted in the profiles subplot as vertical lines
    score_name: str
        name of the scoring method used, i.e. 'ClaSP'
    font_size: int
        for plotting

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure with 1 + len(profiles) subplots, one for the time series
        and others for each profile
    axes : np.ndarray
        Array of the figure's Axe objects
    """
    # Checks availability of plotting libraries
    _check_soft_dependencies("matplotlib", "seaborn")
    import matplotlib.pyplot as plt

    ts = check_X(ts)

    fig, ax = plt.subplots(
        len(profiles) + 1,
        1,
        sharex=True,
        gridspec_kw={"hspace": 0.05},
        figsize=(20, 5 * len(profiles)),
    )
    ax = ax.reshape(-1)

    if true_cps is not None:
        segments = [0] + list(true_cps) + [ts.shape[0]]
        for idx in np.arange(0, len(segments) - 1):
            ax[0].plot(
                np.arange(segments[idx], segments[idx + 1]),
                ts[segments[idx] : segments[idx + 1]],
            )
    else:
        ax[0].plot(np.arange(ts.shape[0]), ts)

    for i, profile in enumerate(profiles):
        ax[i + 1].plot(np.arange(len(profile)), profile, color="b")
        ax[i + 1].set_ylabel(score_name + " " + str(i) + ". Split", fontsize=font_size)

    ax[-1].set_xlabel("split point $s$", fontsize=font_size)
    ax[0].set_title(ts_name, fontsize=font_size)

    for a in ax:
        for tick in a.xaxis.get_major_ticks():
            tick.label1.set_fontsize(font_size)

        for tick in a.yaxis.get_major_ticks():
            tick.label1.set_fontsize(font_size)

    if true_cps is not None:
        for idx, true_cp in enumerate(true_cps):
            ax[0].axvline(
                x=true_cp,
                linewidth=2,
                color="r",
                label="True Change Point" if idx == 0 else None,
            )

    if found_cps is not None:
        for idx, found_cp in enumerate(found_cps):
            ax[0].axvline(
                x=found_cp,
                linewidth=2,
                color="g",
                label="Predicted Change Point" if idx == 0 else None,
            )
            ax[idx + 1].axvline(
                x=found_cp,
                linewidth=2,
                color="g",
                label="Predicted Change Point" if idx == 0 else None,
            )

    ax[0].legend(prop={"size": font_size})

    return fig, ax


def _coerce_univariate_series(y):
    """Coerce univariate array-like, Series, or single-column DataFrame to Series."""
    if isinstance(y, pd.Series):
        return y
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError(
                f"Expected univariate series or 1-column DataFrame, got {y.shape[1]} "
                "columns."
            )
        return y.iloc[:, 0]
    return pd.Series(np.asarray(y))


def _coerce_boolean_mask(anomalies):
    """Coerce boolean mask from Series, 1-column DataFrame, or array-like."""
    if isinstance(anomalies, pd.DataFrame):
        if anomalies.shape[1] != 1:
            raise ValueError(
                "Expected 1-column DataFrame for boolean anomaly mask, got "
                f"{anomalies.shape[1]} columns."
            )
        return anomalies.iloc[:, 0].astype(bool)
    if isinstance(anomalies, pd.Series):
        return anomalies.astype(bool)
    return np.asarray(anomalies, dtype=bool)


def _extract_interval_bounds(intervals):
    """Extract (left, right) pairs from interval DataFrames, Series, or iterables."""
    if isinstance(intervals, pd.DataFrame):
        if "ilocs" in intervals.columns:
            raw = intervals["ilocs"]
        elif intervals.shape[1] == 1:
            raw = intervals.iloc[:, 0]
        else:
            raise ValueError(
                "Expected intervals DataFrame with an 'ilocs' column or a single "
                f"interval column, got columns {list(intervals.columns)}."
            )
    else:
        raw = intervals

    bounds = []
    for interval in raw:
        if hasattr(interval, "left") and hasattr(interval, "right"):
            bounds.append((interval.left, interval.right))
        else:
            left, right = interval
            bounds.append((left, right))
    return bounds


def _coerce_change_points(change_points):
    """Coerce scalar, Series, DataFrame, or sequence of change points to a list."""
    if change_points is None:
        return []
    if isinstance(change_points, (pd.DataFrame, pd.Series)):
        return list(change_points.values.flatten())
    if isinstance(change_points, (list, tuple, np.ndarray, pd.Index)):
        return list(change_points)
    return [change_points]


def plot_series_with_anomalies(
    y,
    anomalies=None,
    title=None,
    xlabel=None,
    ylabel=None,
    label_normal="Not Anomalous",
    label_anomalous="Anomalous",
    anomaly_color="tab:orange",
    legend=True,
    figsize=None,
    ax=None,
):
    """Plot a univariate time series with point anomalies highlighted as markers.

    Parameters
    ----------
    y : pd.Series, 1-column pd.DataFrame, or 1D array-like
        Univariate time series to plot.
    anomalies : pd.Series, 1-column pd.DataFrame, or 1D bool array-like, optional
        Boolean mask aligned with ``y`` indicating anomalous points (``True`` for
        anomalous, ``False`` otherwise). If None, only ``y`` is plotted.
    title : str, optional (default=None)
        Title to set on the axes.
    xlabel : str, optional (default=None)
        X-axis label.
    ylabel : str, optional (default=None)
        Y-axis label.
    label_normal : str, optional (default="Not Anomalous")
        Legend label for the time series line.
    label_anomalous : str, optional (default="Anomalous")
        Legend label for anomalous scatter points.
    anomaly_color : str, optional (default="tab:orange")
        Matplotlib color for anomalous scatter points.
    legend : bool, optional (default=True)
        Whether to display a legend on ``ax``.
    figsize : tuple of (float, float), optional (default=None)
        Figure size passed to ``plt.subplots`` when ``ax`` is None.
    ax : matplotlib.axes.Axes, optional (default=None)
        Axes on which to draw the plot. If None, a new figure and axes are created.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the plot.
    ax : matplotlib.axes.Axes
        Axes containing the plot.
    """
    _check_soft_dependencies("matplotlib")
    import matplotlib.pyplot as plt

    y_ser = _coerce_univariate_series(y)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    ax.plot(y_ser, label=label_normal)

    if anomalies is not None:
        mask = _coerce_boolean_mask(anomalies)
        anomalous_points = y_ser.loc[mask]
        ax.scatter(
            anomalous_points.index,
            anomalous_points,
            color=anomaly_color,
            label=label_anomalous,
        )

    if title is not None:
        ax.set_title(title)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if legend:
        ax.legend()

    return fig, ax


def plot_series_with_anomaly_intervals(
    y,
    true_anomalies=None,
    predicted_intervals=None,
    title=None,
    xlabel=None,
    ylabel=None,
    label_normal="Not Anomalous",
    label_true="Anomalous",
    label_predicted="Predicted Anomalies",
    predicted_color="tab:green",
    predicted_alpha=0.3,
    legend=True,
    figsize=None,
    ax=None,
):
    """Plot a time series with highlighted anomaly segments and predicted intervals.

    Parameters
    ----------
    y : pd.Series, 1-column pd.DataFrame, or 1D array-like
        Univariate time series to plot.
    true_anomalies : pd.Series, 1-column pd.DataFrame, or 1D bool array-like, optional
        Boolean mask aligned with ``y`` indicating ground-truth anomalous segments.
    predicted_intervals : pd.DataFrame, pd.Series, pd.IntervalIndex, or iterable,
        optional
        Predicted anomaly intervals, e.g., the DataFrame returned by ``CAPA.predict``
        (with an ``"ilocs"`` column of ``pd.Interval`` objects) or an iterable of
        ``pd.Interval`` / ``(left, right)`` pairs.
    title : str, optional (default=None)
        Title to set on the axes.
    xlabel : str, optional (default=None)
        X-axis label.
    ylabel : str, optional (default=None)
        Y-axis label.
    label_normal : str, optional (default="Not Anomalous")
        Legend label for the baseline time series.
    label_true : str, optional (default="Anomalous")
        Legend label for ground-truth anomalous segments.
    label_predicted : str, optional (default="Predicted Anomalies")
        Legend label for shaded predicted anomaly intervals.
    predicted_color : str, optional (default="tab:green")
        Matplotlib color for shaded predicted intervals.
    predicted_alpha : float, optional (default=0.3)
        Transparency for shaded predicted intervals.
    legend : bool, optional (default=True)
        Whether to display a legend on ``ax``.
    figsize : tuple of (float, float), optional (default=None)
        Figure size passed to ``plt.subplots`` when ``ax`` is None.
    ax : matplotlib.axes.Axes, optional (default=None)
        Axes on which to draw the plot. If None, a new figure and axes are created.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the plot.
    ax : matplotlib.axes.Axes
        Axes containing the plot.
    """
    _check_soft_dependencies("matplotlib")
    import matplotlib.pyplot as plt

    y_ser = _coerce_univariate_series(y)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    ax.plot(y_ser, label=label_normal)

    if true_anomalies is not None:
        mask = _coerce_boolean_mask(true_anomalies)
        ax.plot(y_ser.loc[mask], label=label_true)

    if predicted_intervals is not None:
        for i, (left, right) in enumerate(
            _extract_interval_bounds(predicted_intervals)
        ):
            label = label_predicted if i == 0 else None
            ax.axvspan(
                left,
                right,
                color=predicted_color,
                alpha=predicted_alpha,
                label=label,
            )

    if title is not None:
        ax.set_title(title)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if legend:
        ax.legend()

    return fig, ax


def plot_series_with_change_points(
    y,
    true_change_points=None,
    predicted_change_points=None,
    title=None,
    xlabel=None,
    ylabel=None,
    label_true="True Change Points",
    label_predicted="Predicted Change Points",
    true_color="tab:orange",
    predicted_color="tab:green",
    linestyle="--",
    legend=True,
    figsize=None,
    ax=None,
):
    """Plot a time series with ground-truth and/or predicted change points.

    Parameters
    ----------
    y : pd.Series, 1-column pd.DataFrame, or 1D array-like
        Univariate time series to plot.
    true_change_points : scalar, sequence, pd.Series, or pd.DataFrame, optional
        Ground-truth change point location(s) matching ``y.index`` (e.g., timestamps
        or integer positions).
    predicted_change_points : scalar, sequence, pd.Series, or pd.DataFrame, optional
        Predicted change point location(s), e.g., output of
        ``BinarySegmentation.fit_predict``.
    title : str, optional (default=None)
        Title to set on the axes.
    xlabel : str, optional (default=None)
        X-axis label.
    ylabel : str, optional (default=None)
        Y-axis label.
    label_true : str, optional (default="True Change Points")
        Legend label for ground-truth change point vertical lines.
    label_predicted : str, optional (default="Predicted Change Points")
        Legend label for predicted change point vertical lines.
    true_color : str, optional (default="tab:orange")
        Matplotlib color for ground-truth change point lines.
    predicted_color : str, optional (default="tab:green")
        Matplotlib color for predicted change point lines.
    linestyle : str, optional (default="--")
        Matplotlib line style for change point vertical lines.
    legend : bool, optional (default=True)
        Whether to display a legend on ``ax``.
    figsize : tuple of (float, float), optional (default=None)
        Figure size passed to ``plt.subplots`` when ``ax`` is None.
    ax : matplotlib.axes.Axes, optional (default=None)
        Axes on which to draw the plot. If None, a new figure and axes are created.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the plot.
    ax : matplotlib.axes.Axes
        Axes containing the plot.
    """
    _check_soft_dependencies("matplotlib")
    import matplotlib.pyplot as plt

    y_ser = _coerce_univariate_series(y)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    ax.plot(y_ser)

    for i, cp in enumerate(_coerce_change_points(true_change_points)):
        label = label_true if i == 0 else None
        ax.axvline(cp, color=true_color, linestyle=linestyle, label=label)

    for i, cp in enumerate(_coerce_change_points(predicted_change_points)):
        label = label_predicted if i == 0 else None
        ax.axvline(cp, color=predicted_color, linestyle=linestyle, label=label)

    if title is not None:
        ax.set_title(title)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if legend and (
        true_change_points is not None or predicted_change_points is not None
    ):
        ax.legend()

    return fig, ax
