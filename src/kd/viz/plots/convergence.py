
from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

from kd.search.recorder import BEST_SCORE_KEY
from kd.viz.axes import _get_axes, integer_ticks, value_axis, visible_change
from kd.viz.style import (
    FIGSIZE_SINGLE,
    FONTSIZE,
    INK_2,
    MARKER_SIZE,
    RING_WIDTH,
    SERIES,
    SURFACE,
    isolated_point_marks,
    style_context,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes

    from kd.search.result import ExperimentResult

logger = logging.getLogger(__name__)


def flat_value(values: Sequence[float]) -> float | None:
    finite = [
        float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(v)
    ]
    if len(finite) < 2:
        return None
    if max(finite) - min(finite) <= visible_change(finite):
        return finite[-1]
    return None


def has_one_score(result: ExperimentResult) -> bool:
    return len(result.recorder.get(BEST_SCORE_KEY)) == 1


def plot_convergence(
    result: ExperimentResult,
    ax: Axes | None = None,
    *,
    style: dict[str, Any] | None = None,
) -> list[str]:
    ax = _get_axes(ax, style, figsize=FIGSIZE_SINGLE)
    warnings: list[str] = []
    scores = result.recorder.get(BEST_SCORE_KEY)


    ylabel = f"Best {result.score_kind}"

    if not scores:
        warnings.append(
            f"No {BEST_SCORE_KEY} data in recorder; skipping convergence plot"
        )
        with style_context(style):
            ax.set_xlabel("Iteration")
            ax.set_ylabel(ylabel)
            integer_ticks(ax)
            ax.set_title("Convergence")
            ax.text(
                0.5,
                0.5,
                "No data",
                transform=ax.transAxes,
                ha="center",
                va="center",
            )
        return warnings

    iterations = list(range(len(scores)))





    finite_scores = [
        float(v) if isinstance(v, (int, float)) and math.isfinite(v) else float("nan")
        for v in scores
    ]



    finite_indices = [i for i, v in enumerate(finite_scores) if not math.isnan(v)]
    if not finite_indices:
        warnings.append(
            f"No finite {BEST_SCORE_KEY} data in recorder; skipping convergence plot"
        )
        with style_context(style):
            ax.set_xlabel("Iteration")
            ax.set_ylabel(ylabel)
            integer_ticks(ax)
            ax.set_title("Convergence")
            ax.text(
                0.5,
                0.5,
                "No finite data",
                transform=ax.transAxes,
                ha="center",
                va="center",
            )
        return warnings

    with style_context(style):
        ax.plot(
            iterations,
            finite_scores,
            color=SERIES[0],
            **isolated_point_marks(finite_scores),
        )
        _label_final_value(ax, finite_scores, finite_indices[-1])
        ax.set_xlabel("Iteration")
        ax.set_ylabel(ylabel)
        integer_ticks(ax, min_ticks=1)
        value_axis(ax, [finite_scores[index] for index in finite_indices])




        constant = flat_value(scores)
        if constant is None:
            ax.set_title("Convergence")
        else:



            first_finite = finite_indices[0]
            reached = (
                "the first iteration"
                if first_finite == 0
                else f"iteration {first_finite}"
            )
            ax.set_title(
                f"Convergence\nbest {result.score_kind} constant at {constant:.4g} "
                f"(reached at {reached})",
                fontsize=FONTSIZE,
            )

    return warnings


def _label_final_value(ax: Axes, scores: list[float], last: int) -> None:
    value = scores[last]
    ax.scatter(
        [last],
        [value],
        s=MARKER_SIZE**2,
        color=SERIES[0],
        edgecolors=SURFACE,
        linewidths=RING_WIDTH,
        zorder=3,
    )
    ax.annotate(
        f"{value:.4g}",
        (last, value),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
        color=INK_2,
    )
    ax.margins(x=0.08)
