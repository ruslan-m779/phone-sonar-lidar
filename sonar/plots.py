"""Shared figure style."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
# One hue, light to dark: more echo power is darker.
POWER_MAP = LinearSegmentedColormap.from_list("power", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left", "axes.labelcolor": MUTED,
    "axes.edgecolor": AXIS, "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "lines.linewidth": 2, "legend.frameon": False, "legend.labelcolor": MUTED,
    "figure.constrained_layout.use": True, "savefig.dpi": 160,
})


def range_time(ax, t, ranges, power, floor, span=35):
    """Echo power against time and range, in dB above `floor`."""
    import numpy as np
    level = 10 * np.log10(power.T / floor + 1e-12)
    image = ax.pcolormesh(t, ranges, level, cmap=POWER_MAP, vmin=0, vmax=span, rasterized=True)
    ax.grid(False)
    ax.set_ylabel("Range (m)")
    return image
