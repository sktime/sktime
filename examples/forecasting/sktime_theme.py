"""Plot theme for the forecasting tutorials, based on the sktime brand colours.

Usage in a notebook::

    import sktime_theme
    from sktime_theme import plot_series

    sktime_theme.apply()
"""

import matplotlib.pyplot as plt
from cycler import cycler

from sktime.utils.plotting import plot_series as _plot_series

# brand colours, see sktime-webpage/DESIGN.md
BLUE = "#01309B"
GREEN = "#09E1AC"
SKY = "#3496FE"
INK = "#010C23"
GREEN_DEEP = "#0A7D5E"  # readable green for thin lines and text on white
SLATE = "#64748B"

COLORS = [BLUE, GREEN, SKY, INK, GREEN_DEEP, SLATE]


def apply():
    """Set the matplotlib defaults for all following plots."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.prop_cycle": cycler(color=COLORS),
            "font.family": ["Open Sans", "DejaVu Sans"],
            "text.color": INK,
            "axes.labelcolor": SLATE,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "axes.edgecolor": "#CBD5E1",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.8,
            "lines.linewidth": 1.8,
            "lines.markersize": 4,
            "legend.frameon": False,
            "legend.labelcolor": INK,
        }
    )


def plot_series(*series, **kwargs):
    """Run ``sktime.utils.plotting.plot_series`` with the brand colours."""
    kwargs.setdefault("colors", COLORS[: len(series)])
    return _plot_series(*series, **kwargs)
