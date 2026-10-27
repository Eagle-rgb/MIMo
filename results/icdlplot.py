import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from cycler import cycler
import numpy as np

# 22.10.2026 The house palette of the Kobayashi-pipeline artifact: cool slate greys instead of
# matplotlib's black and neutral grey. Chrome (text, axis, grid) is muted so the data carries the
# contrast. Use these names in plots rather than "lightgray"/"tab:gray"/"black".
INK = "#18202b"      # titles, emphasised text
MUTED = "#5a6574"    # axis labels, tick labels, annotations
SLATE = "#6d7686"    # neutral data grey (reference lines, individual points)
PALE = "#bcc4cf"     # secondary data grey (connecting lines, background series)
LINE = "#d5dbe2"     # axis line, tick marks, grid
SUNK = "#e9edf1"     # shaded regions, title boxes

# Default series colours, for plots that do not pick their own.
CYCLE = ["#2a64c9", "#d4531b", "#11907a", "#b98a00", SLATE, INK]

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.linewidth": 1.0,
    "lines.linewidth": 2.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    # Colours.
    "text.color": MUTED,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": INK,
    "axes.edgecolor": LINE,
    "xtick.color": LINE,
    "ytick.color": LINE,
    "xtick.labelcolor": MUTED,
    "ytick.labelcolor": MUTED,
    "legend.labelcolor": INK,
    "axes.prop_cycle": cycler(color=CYCLE),
    # Only the x axis is drawn; values are read off a dashed horizontal grid instead of y ticks.
    # A plot that needs the left spine back: ax.spines["left"].set_visible(True).
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": LINE,
    "grid.linestyle": (0, (2, 3)),
    "grid.linewidth": 0.8,
    "xtick.major.size": 3,
    "ytick.major.size": 0,
    "ytick.major.pad": 4,
    "legend.frameon": False,
    "errorbar.capsize": 2,
})

AGES = [1, 3, 6, 9]

def color_gradient(n):
    """ n equally spaced colors from SLATE (age 1) to tab:orange (age 9), both included, as hex
    strings. Linear in RGB.
    """
    start = np.array(mcolors.to_rgb(SLATE))
    end = np.array(mcolors.to_rgb("tab:orange"))
    return [mcolors.to_hex(start + t * (end - start)) for t in np.linspace(0, 1, n)]

# 22.10.2026 Age 1 was neutral grey #808080 (3 and 6 the RGB steps towards tab:orange); it is
# SLATE now, and the steps are derived rather than hand-typed so the two cannot drift apart.
COLORS = dict(zip(AGES, color_gradient(len(AGES))))

def figsize(fac, doublecol=False):
    # single column width and height.
    w = 3.5
    h = 3.5
    if doublecol:
        fac *= 2.0
    return (w * fac, h * fac)

def draw_colorbar(fig, axes, panels, cmap, cbar_label=None, cbar_fraction=None, labelpad=-24, shrink=0.7):
    if cbar_label is None:
        cbar_label = "Success Rate [%]"
    mappable = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=100))
    mappable.set_array([])
    fraction = (cbar_fraction if cbar_fraction is not None
                else (0.05 if len(panels) == 1 else 0.02))
    cbar = fig.colorbar(mappable, ax=axes, orientation='vertical', fraction=fraction,
                        location='right', pad=0.01, shrink=shrink)
    # The notebook pulls the label onto the bar with labelpad=-20; at a single-panel width
    # that lands it on top of the 0%/100% ticks, so it sits just clear of them instead.
    cbar.set_label(cbar_label, rotation=90, labelpad=labelpad)
    cbar.outline.set_visible(False)
    cbar.set_ticks([0, 100])
    cbar.set_ticklabels(['0%', '100%'])