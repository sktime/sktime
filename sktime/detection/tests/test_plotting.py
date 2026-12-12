import datetime

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.detection.plotting import (
    plot_series_with_anomalies,
    plot_series_with_anomaly_intervals,
    plot_series_with_change_points,
    plot_time_series_with_change_points,
    plot_time_series_with_profiles,
)


@pytest.fixture
def time_series_data():
    ts_data = np.random.rand(100)
    ts = pd.DataFrame({"Data": ts_data})
    dates = pd.date_range(start="2026-05-07", periods=len(ts_data), freq="h")
    true_cps = [4, 8]
    true_cps_dates = dates[[4, 8]]
    font_size = 12
    ts_name = "Test Time Series"
    profiles = np.array([np.random.rand(100) for _ in range(20)])
    found_cps = [35, 65]
    score_name = "Custom Score"
    return {
        "ts_name": ts_name,
        "ts": ts,
        "true_cps": true_cps,
        "true_cps_dates": true_cps_dates,
        "font_size": font_size,
        "profiles": profiles,
        "found_cps": found_cps,
        "score_name": score_name,
    }


@pytest.mark.skipif(
    not _check_soft_dependencies("matplotlib", "seaborn", severity="none"),
    reason="Seaborn is required as a dependency for this plot.",
)
def test_plot_time_series_with_change_points(time_series_data):
    import matplotlib.pyplot as plt

    # Access data from the fixture
    ts_name = time_series_data["ts_name"]
    ts = time_series_data["ts"]
    true_cps = time_series_data["true_cps"]
    true_cps_dates = time_series_data["true_cps_dates"]
    font_size = time_series_data["font_size"]

    fig, ax = plot_time_series_with_change_points(
        ts_name, ts, true_cps, font_size=font_size
    )

    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    assert ax.get_title() == ts_name
    assert len(true_cps_dates) == len(true_cps)


@pytest.mark.skipif(
    not _check_soft_dependencies("seaborn", "matplotlib", severity="none"),
    reason="Seaborn is required as a dependency for this plot.",
)
def test_plot_time_series_with_profiles(time_series_data):
    import matplotlib.pyplot as plt

    # Access data from the fixture
    ts_name = time_series_data["ts_name"]
    ts = time_series_data["ts"]
    true_cps = time_series_data["true_cps"]
    font_size = time_series_data["font_size"]
    profiles = time_series_data["profiles"]
    found_cps = time_series_data["found_cps"]
    score_name = time_series_data["score_name"]

    fig, ax = plot_time_series_with_profiles(
        ts_name, ts, profiles, true_cps, found_cps, score_name, font_size
    )

    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, np.ndarray)
    assert ax[0].get_title() == ts_name
    plt.close(fig)


@pytest.mark.skipif(
    not _check_soft_dependencies("matplotlib", severity="none"),
    reason="matplotlib is required for plotting.",
)
def test_plot_time_series_with_change_points_custom_ax(time_series_data):
    import matplotlib.pyplot as plt

    fig_in, ax_in = plt.subplots()
    fig, ax = plot_time_series_with_change_points(
        time_series_data["ts_name"],
        time_series_data["ts"],
        time_series_data["true_cps"],
        ax=ax_in,
    )
    assert fig is fig_in
    assert ax is ax_in
    plt.close(fig)


@pytest.mark.skipif(
    not _check_soft_dependencies("matplotlib", severity="none"),
    reason="matplotlib is required for plotting.",
)
def test_plot_series_with_anomalies():
    import matplotlib.pyplot as plt

    y = pd.Series([1.0, 2.0, 10.0, 2.5, 1.5], name="data")
    anomalies = pd.Series([False, False, True, False, False])

    fig, ax = plot_series_with_anomalies(
        y, anomalies=anomalies, title="Anomalies", xlabel="Time", ylabel="Traffic"
    )
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    assert ax.get_title() == "Anomalies"
    assert ax.get_xlabel() == "Time"
    assert ax.get_ylabel() == "Traffic"
    assert len(ax.collections) == 1
    plt.close(fig)

    # Custom ax should be reused without creating a new figure
    fig_in, axes_in = plt.subplots(1, 2)
    fig_out, ax_out = plot_series_with_anomalies(y, anomalies=anomalies, ax=axes_in[1])
    assert fig_out is fig_in
    assert ax_out is axes_in[1]
    plt.close(fig_in)


@pytest.mark.skipif(
    not _check_soft_dependencies("matplotlib", severity="none"),
    reason="matplotlib is required for plotting.",
)
def test_plot_series_with_anomaly_intervals():
    import matplotlib.pyplot as plt

    y = pd.Series(np.linspace(0, 1, 20))
    true_anomalies = pd.Series([5 <= i <= 10 for i in range(20)])
    intervals_df = pd.DataFrame(
        {
            "ilocs": [
                pd.Interval(4, 11, closed="left"),
                pd.Interval(15, 18, closed="left"),
            ]
        }
    )

    fig, ax = plot_series_with_anomaly_intervals(
        y,
        true_anomalies=true_anomalies,
        predicted_intervals=intervals_df,
        figsize=(8, 3),
    )
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    # Legend label should not be duplicated across multiple intervals
    _, labels = ax.get_legend_handles_labels()
    assert labels.count("Predicted Anomalies") == 1
    plt.close(fig)

    # Custom ax reuse with tuple intervals
    fig_in, ax_in = plt.subplots()
    fig_out, ax_out = plot_series_with_anomaly_intervals(
        y, predicted_intervals=[(2, 5)], ax=ax_in
    )
    assert fig_out is fig_in
    assert ax_out is ax_in
    plt.close(fig_in)


@pytest.mark.skipif(
    not _check_soft_dependencies("matplotlib", severity="none"),
    reason="matplotlib is required for plotting.",
)
def test_plot_series_with_change_points():
    import matplotlib.pyplot as plt

    dates = pd.date_range("1980-01-01", periods=60, freq="MS")
    y = pd.Series(np.arange(60, dtype=float), index=dates, name="KSI")
    actual_cp = datetime.datetime(1983, 2, 1)
    predicted_cps = pd.DataFrame(
        {"ilocs": [datetime.datetime(1982, 6, 1), datetime.datetime(1983, 2, 1)]}
    )

    fig, ax = plot_series_with_change_points(
        y,
        true_change_points=actual_cp,
        predicted_change_points=predicted_cps,
        label_true="Wearing Seatbelts Made Compulsory",
        xlabel="Date",
        ylabel="KSI",
    )
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    _, labels = ax.get_legend_handles_labels()
    assert labels.count("Predicted Change Points") == 1
    assert labels.count("Wearing Seatbelts Made Compulsory") == 1
    plt.close(fig)

    # Custom ax reuse
    fig_in, ax_in = plt.subplots()
    fig_out, ax_out = plot_series_with_change_points(
        y, true_change_points=actual_cp, ax=ax_in
    )
    assert fig_out is fig_in
    assert ax_out is ax_in
    plt.close(fig_in)
