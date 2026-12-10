"""Shared publication style for the COLING quantitative figures."""
from __future__ import annotations

from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


INK = "#25313B"
MUTED = "#65727D"
GRID = "#D9E0E4"
ROW_BAND = "#F4F6F7"
WHITE = "#FFFFFF"

BLUE = "#0072B2"
SKY = "#56B4E9"
ORANGE = "#D55E00"
PURPLE = "#8E63B0"
TEAL = "#009E73"
DARK_TEAL = "#006D5B"


def configure_style(svg_hashsalt: str) -> None:
    """Apply one compact, editable, colorblind-safe style across paper figures."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "font.weight": "normal",
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.7,
            "axes.titlesize": 8.5,
            "axes.titleweight": "semibold",
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.unicode_minus": False,
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": svg_hashsalt,
        }
    )


def resolved_interval(low: float, high: float) -> bool:
    """Return whether a confidence interval excludes zero."""
    return bool(low > 0 or high < 0)


def forest_point(
    ax: plt.Axes,
    estimate: float,
    low: float,
    high: float,
    y: float,
    color: str,
    *,
    resolved: bool | None = None,
    marker_size: float = 5.7,
    line_width: float = 1.35,
    cap_size: float = 2.2,
    zorder: int = 3,
) -> Any:
    """Draw a confidence interval with redundant filled/open evidence status."""
    if resolved is None:
        resolved = resolved_interval(low, high)
    face = color if resolved else WHITE
    return ax.errorbar(
        estimate,
        y,
        xerr=np.asarray([[estimate - low], [high - estimate]]),
        fmt="o",
        color=color,
        ecolor=color,
        markerfacecolor=face,
        markeredgecolor=color,
        markeredgewidth=1.05,
        markersize=marker_size,
        linewidth=line_width,
        capsize=cap_size,
        capthick=line_width,
        zorder=zorder,
    )


def style_forest_axis(ax: plt.Axes, *, zero_line: bool = True) -> None:
    """Use a quiet axis treatment that keeps intervals visually dominant."""
    if zero_line:
        ax.axvline(0, color=MUTED, linewidth=0.85, linestyle=(0, (3, 2)), zorder=1)
    ax.grid(axis="x", color=GRID, linewidth=0.55, zorder=0)
    ax.tick_params(axis="x", labelsize=7.1, length=2.4, width=0.6, pad=2.5)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(INK)
    ax.spines["bottom"].set_linewidth(0.75)


def interval_status_handles() -> list[mpl.lines.Line2D]:
    """Legend handles for filled/open confidence-interval status."""
    return [
        mpl.lines.Line2D(
            [0], [0], marker="o", linestyle="none", markersize=5.0,
            markerfacecolor=INK, markeredgecolor=INK, label="CI excludes 0",
        ),
        mpl.lines.Line2D(
            [0], [0], marker="o", linestyle="none", markersize=5.0,
            markerfacecolor=WHITE, markeredgecolor=INK, label="CI includes 0",
        ),
    ]
