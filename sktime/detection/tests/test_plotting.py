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


def _patch_x_bounds(patch):
    """Return (xmin, xmax) for both Matplotlib <3.9 Polygon and >=3.9 Rectangle."""
    if hasattr(patch, "get_x") and hasattr(patch, "get_width"):
        x0 = patch.get_x()
        return x0, x0 + patch.get_width()
    xs = np.asarray(patch.get_xy())[:, 0]
    return xs.min(), xs.max()


@pytest.mark.skipif(
    not _check_soft_dependencies("matplotlib", severity="none"),
    reason="matplotlib is required for plotting.",
)
def test_plot_series_with_anomaly_intervals_gaps_and_ilocs():
    """Verify separated true anomalies keep NaN gaps and ilocs map onto y.index."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    # Separated true anomaly runs should preserve NaN gaps instead of connecting
    y_gap = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    mask = pd.Series([True, True, False, False, True, True])
    fig, ax = plot_series_with_anomaly_intervals(y_gap, true_anomalies=mask)
    anom_ydata = np.asarray(ax.lines[1].get_ydata(), dtype=float)
    assert np.isnan(anom_ydata[2]) and np.isnan(anom_ydata[3])
    assert not np.isnan(anom_ydata[0]) and not np.isnan(anom_ydata[5])
    assert len(ax.collections) == 0
    plt.close(fig)

    # Singleton anomaly runs should remain visible via scatter markers
    y_single = pd.Series([0.0, 10.0, 0.0, 20.0, 0.0])
    mask_single = pd.Series([False, True, False, True, False])
    fig, ax = plot_series_with_anomaly_intervals(y_single, true_anomalies=mask_single)
    assert len(ax.collections) == 1
    offsets = ax.collections[0].get_offsets()
    assert len(offsets) == 2
    assert np.allclose(offsets[:, 0], [1.0, 3.0])
    assert np.allclose(offsets[:, 1], [10.0, 20.0])
    plt.close(fig)

    # Positional "ilocs" intervals on DatetimeIndex (including right == len(y))
    dates = pd.date_range("2020-01-01", periods=10, freq="D")
    y_dt = pd.Series(np.arange(10, dtype=float), index=dates)
    ilocs_df = pd.DataFrame(
        {
            "ilocs": [
                pd.Interval(2, 5, closed="left"),
                pd.Interval(8, 10, closed="left"),
            ],
            "labels": [1, 1],
        }
    )
    fig, ax = plot_series_with_anomaly_intervals(y_dt, predicted_intervals=ilocs_df)
    assert len(ax.patches) == 2
    x0_min, x0_max = _patch_x_bounds(ax.patches[0])
    x1_min, x1_max = _patch_x_bounds(ax.patches[1])
    assert np.isclose(x0_min, mdates.date2num(dates[2]))
    assert np.isclose(x0_max, mdates.date2num(dates[5]))
    assert np.isclose(x1_min, mdates.date2num(dates[8]))
    assert np.isclose(x1_max, mdates.date2num(dates[-1] + pd.Timedelta(days=1)))
    plt.close(fig)

    # Offset integer index: "ilocs" maps positionally, tuples stay direct coordinates
    y_off = pd.Series(np.arange(10, dtype=float), index=range(100, 110))
    fig, ax = plot_series_with_anomaly_intervals(
        y_off,
        predicted_intervals=pd.DataFrame({"ilocs": [pd.Interval(1, 4, closed="left")]}),
    )
    xmin, xmax = _patch_x_bounds(ax.patches[0])
    assert np.isclose(xmin, 101)
    assert np.isclose(xmax, 104)
    plt.close(fig)

    fig, ax = plot_series_with_anomaly_intervals(
        y_off, predicted_intervals=[(102, 106)]
    )
    xmin, xmax = _patch_x_bounds(ax.patches[0])
    assert np.isclose(xmin, 102)
    assert np.isclose(xmax, 106)
    plt.close(fig)


@pytest.mark.skipif(
    not _check_soft_dependencies("matplotlib", severity="none"),
    reason="matplotlib is required for plotting.",
)
def test_plot_helpers_period_index():
    """Verify PeriodIndex series (e.g. load_airline) plot cleanly without mutation."""
    import matplotlib.pyplot as plt

    periods = pd.period_range("2020-01", periods=6, freq="M")
    y_per = pd.Series([1.0, 2.0, 10.0, 3.0, 2.0, 1.0], index=periods)
    mask_per = pd.Series([False, False, True, False, False, False], index=periods)

    fig, ax = plot_series_with_anomalies(y_per, anomalies=mask_per)
    assert isinstance(y_per.index, pd.PeriodIndex)
    assert len(ax.collections) == 1
    plt.close(fig)

    fig, ax = plot_series_with_anomaly_intervals(
        y_per,
        true_anomalies=mask_per,
        predicted_intervals=pd.DataFrame({"ilocs": [pd.Interval(1, 4, closed="left")]}),
    )
    assert len(ax.patches) == 1
    plt.close(fig)

    fig, ax = plot_series_with_change_points(
        y_per,
        true_change_points=periods[2],
        predicted_change_points=pd.DataFrame({"ilocs": [3]}),
    )
    assert pd.Timestamp(ax.lines[1].get_xdata()[0]) == periods[2].to_timestamp()
    assert pd.Timestamp(ax.lines[2].get_xdata()[0]) == periods[3].to_timestamp()
    plt.close(fig)


@pytest.mark.skipif(
    not _check_soft_dependencies("matplotlib", severity="none"),
    reason="matplotlib is required for plotting.",
)
def test_plot_series_with_change_points_ilocs_mapping():
    """Verify positional ilocs map onto DatetimeIndex and offset indices."""
    import matplotlib.pyplot as plt

    dates = pd.date_range("1980-01-01", periods=60, freq="MS")
    y = pd.Series(np.arange(60, dtype=float), index=dates, name="KSI")
    actual_cp = datetime.datetime(1983, 2, 1)
    # Standard BaseDetector.predict() format with integer positional "ilocs"
    predicted_ilocs = pd.DataFrame({"ilocs": [12, 36], "labels": [1, 2]})

    fig, ax = plot_series_with_change_points(
        y,
        true_change_points=actual_cp,
        predicted_change_points=predicted_ilocs,
    )
    # lines[0] is series, lines[1] is actual_cp, lines[2..3] are predicted_ilocs
    assert len(ax.lines) == 4
    assert pd.Timestamp(ax.lines[1].get_xdata()[0]) == pd.Timestamp(actual_cp)
    assert pd.Timestamp(ax.lines[2].get_xdata()[0]) == dates[12]
    assert pd.Timestamp(ax.lines[3].get_xdata()[0]) == dates[36]
    plt.close(fig)

    # Empty ilocs DataFrame should plot cleanly without legend warnings
    empty_ilocs = pd.DataFrame({"ilocs": pd.array([], dtype="int64")})
    fig, ax = plot_series_with_change_points(y, predicted_change_points=empty_ilocs)
    assert len(ax.lines) == 1
    plt.close(fig)

    # Offset integer index: "ilocs" maps positionally, plain list stays coordinate
    y_off = pd.Series(np.arange(10, dtype=float), index=range(100, 110))
    fig, ax = plot_series_with_change_points(
        y_off,
        true_change_points=[103],
        predicted_change_points=pd.DataFrame({"ilocs": [6]}),
    )
    assert np.isclose(ax.lines[1].get_xdata()[0], 103)
    assert np.isclose(ax.lines[2].get_xdata()[0], 106)
    plt.close(fig)
