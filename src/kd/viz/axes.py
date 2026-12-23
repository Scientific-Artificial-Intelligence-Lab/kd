
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from matplotlib.ticker import MaxNLocator

from kd.viz.style import style_context

if TYPE_CHECKING:
    from matplotlib.axes import Axes




FULL_FIGURE = (0.0, 0.0, 1.0, 1.0)


_VISIBLE_CHANGE = 1e-4
_ROUNDING = 1e-9


_FLAT_RANGE = 500
_ZERO_RANGE = 0.05


def _get_axes(
    ax: Axes | None,
    style: dict[str, Any] | None,
    *,
    figsize: tuple[float, float] = (7, 4),
    fill: bool = False,
) -> Axes:
    if ax is None:
        import matplotlib.pyplot as plt

        with style_context(style):
            if fill:
                ax = plt.figure(figsize=figsize).add_axes(FULL_FIGURE)
            else:
                _, ax = plt.subplots(figsize=figsize, layout="constrained")
    return ax


def integer_ticks(
    ax: Axes, axis: Literal["x", "y"] = "x", *, min_ticks: int = 2
) -> None:
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(MaxNLocator(integer=True, min_n_ticks=min_ticks))


def visible_change(values: Sequence[float]) -> float:
    return max(_ROUNDING, _VISIBLE_CHANGE * max(map(abs, values)))


def value_axis(ax: Axes, values: Sequence[float]) -> None:
    if ax.get_yscale() == "linear" and ax.yaxis.isDefault_majfmt:
        ax.ticklabel_format(axis="y", useOffset=False)
    least = visible_change(values)
    if max(values) - min(values) <= least:
        zero = max(map(abs, values)) <= _ROUNDING
        half = _ZERO_RANGE if zero else _FLAT_RANGE * least

        ends = [(0.0, values[-1] - half), (0.0, values[-1] + half)]
        ax.update_datalim(ends, updatex=False)
        ax.autoscale_view(scalex=False)


def value_bar_scale(
    ax: Axes,
    heights: Sequence[float],
    *,
    headroom: float,
    axis: Literal["x", "y"] = "y",
) -> None:
    if heights and all(height > 0 for height in heights):
        ax.set(
            **{
                f"{axis}scale": "log",
                f"{axis}lim": (min(heights) / 10.0, max(heights) * 10.0),
            }
        )
    elif axis == "x":
        ax.margins(x=headroom)
    else:
        ax.margins(y=headroom)
